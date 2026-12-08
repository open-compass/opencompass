"""Lean 4 verification utilities shared by the FATE benchmark series.

The verification logic is a faithful port of the official evaluator:

    https://github.com/frenzymath/FATE-Eval
    - src/lean_verifier/utils.py     (CodeUtil / static precheck)
    - src/lean_verifier/verifier.py  (Lean invocation and pass/complete rules)

Only the verification half is ported; generation stays inside OpenCompass.

Lean itself is a native toolchain, not a Python package.  The shared layout
expected by :class:`LeanVerifier` is::

    $COMPASS_DATA_CACHE/Lean/
        toolchain/bin/lean            # Lean 4 binary (lean / lake)
        toolchain/lib/lean            # core oleans (LEAN_PATH)
        workspaces/<version>/         # lake workspace with Mathlib built
        lean_path.txt                 # optional, pre-computed LEAN_PATH

Environment variables (all optional):

    FATE_LEAN_HOME       override the ``.../compass_data_cache/Lean`` root
    FATE_LEAN_WORKSPACE  override the Mathlib lake workspace
    FATE_LEAN_BIN        override the ``lean`` executable
    FATE_LEAN_PATH       override LEAN_PATH
    FATE_LEAN_TIMEOUT    per-sample timeout in seconds (default 300)
    FATE_LEAN_WORKERS    verification parallelism (default 8)
"""

import hashlib
import json
import os
import os.path as osp
import re
import subprocess
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from opencompass.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_TIMEOUT = 300
DEFAULT_MAX_WORKERS = 8

# Same powers-of-two schedule as the official script (plus N itself).
MAX_K = 64


def resolve_lean_home(lean_home: Optional[str] = None) -> str:
    """Locate the shared Lean asset root."""
    if lean_home:
        return lean_home
    env_home = os.environ.get('FATE_LEAN_HOME')
    if env_home:
        return env_home
    cache_dir = os.environ.get('COMPASS_DATA_CACHE', '')
    if cache_dir:
        return osp.join(cache_dir, 'Lean')
    return osp.join(os.path.expanduser('~'), '.cache/opencompass/Lean')


# ---------------------------------------------------------------------------
# Code utilities (ported verbatim from FATE-Eval src/lean_verifier/utils.py)
# ---------------------------------------------------------------------------


class CodeUtil:

    @staticmethod
    def canonicalize_block(text: str) -> str:
        if text is None:
            return ''
        s = text.replace('\r\n', '\n').replace('\r', '\n')
        s = '\n'.join([line.rstrip() for line in s.split('\n')])
        s = re.sub(r'\s*:=\s*', ' := ', s)
        s = re.sub(r'[ \t]{2,}', ' ', s)
        lines = []
        blank = 0
        for line in s.split('\n'):
            if line.strip() == '':
                blank += 1
            else:
                blank = 0
            if blank <= 1:
                lines.append(line)
        s = '\n'.join(lines)
        return s.strip()

    @staticmethod
    def match_last_lean_code(solution_str: str) -> Optional[str]:
        """Return the last ```lean / ```lean4 block, like upstream."""
        lean4_blocks = re.findall(r'```lean4?\s*([\s\S]*?)```', solution_str)
        if lean4_blocks:
            return lean4_blocks[-1].strip('\n').strip()
        return None

    @staticmethod
    def remove_proof(code: str) -> str:
        if code is None:
            return ''
        pattern = (
            r'(.*?)(?::=\s*by[\s\S]*?)'
            r'(?=^noncomputable\b|^def\b|^lemma\b|^theorem\b|^instance\b|'
            r'^example\b|^class\b|^structure\b|\Z)')

        def replacer(match):
            return match.group(1).strip()

        cleaned_code = re.sub(pattern, replacer, code, flags=re.MULTILINE)
        return cleaned_code.strip()

    @staticmethod
    def remove_comment(code: str) -> str:
        multiline_pattern = r'/-((!)?.*?)-/'
        code = re.sub(multiline_pattern, '', code, flags=re.DOTALL)
        singleline_pattern = r'--.*?$'
        code = re.sub(singleline_pattern, '', code, flags=re.MULTILINE)
        return code

    @staticmethod
    def sanitize_lean_code(code: str) -> str:
        if code is None:
            return ''
        code = CodeUtil.remove_comment(code)
        code = code.replace('\r\n', '\n').replace('\r', '\n')
        code = '\n'.join([line.rstrip() for line in code.split('\n')])
        lines = []
        blank_streak = 0
        for line in code.split('\n'):
            if line.strip() == '':
                blank_streak += 1
            else:
                blank_streak = 0
            if blank_streak <= 1:
                lines.append(line)
        return '\n'.join(lines).strip()

    @staticmethod
    def normalize_headers(code: str) -> Optional[str]:
        if code is None:
            return None
        lines = code.split('\n')
        import_lines = [line for line in lines if 'import' in line]
        has_aesop = any('import Aesop' in line for line in import_lines)
        rest = [
            line for line in lines if not line.strip().startswith('import')
        ]
        if has_aesop:
            header = 'import Mathlib\nimport Aesop'
        else:
            header = 'import Mathlib'
        code_body = '\n'.join(rest).lstrip('\n')
        return f'{header}\n\n{code_body}'

    @staticmethod
    def _iter_blocks(code: str, kind: str) -> List[str]:
        if not code.strip():
            return []
        block_begin = (r'(noncomputable\s+def|def|lemma|theorem|'
                       r'noncomputable\s+instance|instance|example|class|'
                       r'structure)')
        block_end = (r'(?:^noncomputable\b|^def\b|^lemma\b|^theorem\b|'
                     r'^instance\b|^example\b|^variable\b|^open\b|'
                     r'^namespace\b|^section\b|^end\b|^class\b|'
                     r'^structure\b)')
        code_with_newline = code if code.endswith('\n') else code + '\n'
        results = []
        pattern = rf'^{block_begin}.*?(?=\n{block_end}|\Z)'
        matches = re.finditer(pattern, code_with_newline,
                              re.MULTILINE | re.DOTALL)
        for match in matches:
            block_text = match.group(0)
            first_line = block_text.lstrip().split('\n')[0]
            if kind == 'def':
                if (first_line.startswith('noncomputable def ')
                        or first_line.startswith('def ')):
                    results.append(block_text.strip())
            elif kind == 'instance':
                if (first_line.startswith('noncomputable instance ')
                        or first_line.startswith('instance ')):
                    results.append(block_text.strip())
            else:
                if first_line.startswith(kind + ' '):
                    results.append(block_text.strip())
        return results

    @staticmethod
    def extract_components(code: str) -> Dict[str, Any]:
        sanitized = CodeUtil.sanitize_lean_code(code)
        defs = CodeUtil._iter_blocks(sanitized, 'def')
        lemmas = CodeUtil._iter_blocks(sanitized, 'lemma')
        instances = CodeUtil._iter_blocks(sanitized, 'instance')
        theorems = CodeUtil._iter_blocks(sanitized, 'theorem')
        classes = CodeUtil._iter_blocks(sanitized, 'class')
        structures = CodeUtil._iter_blocks(sanitized, 'structure')
        last_theorem = None
        if theorems:
            last_block = theorems[-1]
            first_line = last_block.strip().split('\n')[0]
            name_match = re.match(r'^theorem\s+([A-Za-z_][\w\']*)', first_line)
            if name_match:
                last_theorem = name_match.group(1)
        return {
            'defs': defs,
            'lemmas': lemmas,
            'instances': instances,
            'theorems': theorems,
            'classes': classes,
            'structures': structures,
            'last_theorem': last_theorem,
        }

    @staticmethod
    def check_forbidden(code: str) -> bool:
        text = CodeUtil.sanitize_lean_code(code)
        pattern = r'\b(axiom|opaque|unsafe|unsound)\b'
        return re.search(pattern, text) is not None

    @staticmethod
    def check_presence(codes: List[str], target_text: str) -> Tuple[bool, str]:
        if not codes:
            return True, ''
        if target_text is None:
            return False, codes[0] if codes else ''
        canon_target = CodeUtil.canonicalize_block(target_text)
        for item in codes:
            if item is None:
                continue
            s = str(item)
            if not s.strip():
                continue
            canon_item = CodeUtil.canonicalize_block(s)
            if canon_item not in canon_target:
                first_line = canon_item.split('\n', 1)[0]
                return False, first_line[:120]
        return True, ''

    @staticmethod
    def static_precheck(code: str, formal: str) -> Tuple[bool, str, str]:
        """String-level checks performed before invoking Lean.

        Returns ``(ok, reason, normalized_code)`` where ``normalized_code`` is
        the code that should be handed to the Lean kernel.
        """
        if not code or not formal:
            return False, 'empty code or formal', ''

        normalized_code = CodeUtil.normalize_headers(
            CodeUtil.sanitize_lean_code(code))
        if normalized_code is None:
            return False, 'code normalization failed', ''
        normalized_formal = CodeUtil.normalize_headers(
            CodeUtil.sanitize_lean_code(formal))
        if normalized_formal is None:
            return False, 'formal normalization failed', ''

        if CodeUtil.check_forbidden(normalized_code):
            return False, 'forbidden keywords found', normalized_code

        formal_comps = CodeUtil.extract_components(normalized_formal)
        formal_defs: List[str] = formal_comps.get('defs', [])
        formal_lemmas: List[str] = formal_comps.get('lemmas', [])
        formal_instances: List[str] = formal_comps.get('instances', [])
        formal_structures: List[str] = formal_comps.get('structures', [])
        formal_classes: List[str] = formal_comps.get('classes', [])
        formal_last_theorem: Optional[str] = formal_comps.get('last_theorem')

        formal_lemmas = [
            CodeUtil.remove_proof(lemma) for lemma in formal_lemmas
            if lemma is not None
        ]
        if formal_last_theorem is not None:
            formal_last_theorem = CodeUtil.remove_proof(formal_last_theorem)

        checks = [
            ('def', formal_defs),
            ('lemma', formal_lemmas),
            ('instance', formal_instances),
            ('structure', formal_structures),
            ('class', formal_classes),
        ]

        canon_code = CodeUtil.canonicalize_block(normalized_code)
        for kind, items in checks:
            if items:
                ok, missing = CodeUtil.check_presence(items, canon_code)
                if not ok:
                    return False, f'missing {kind}: {missing}', normalized_code

        if formal_last_theorem:
            ok, missing = CodeUtil.check_presence([formal_last_theorem],
                                                  canon_code)
            if not ok:
                return False, f'missing last_theorem: {missing}', \
                    normalized_code

        return True, 'static checks passed', normalized_code

    @staticmethod
    def strict_statement_check(code: str, formal: str) -> Tuple[bool, str]:
        """Optional, stricter replacement for the official name-only check.

        The upstream ``static_precheck`` only verifies that the *name* of the
        last theorem appears in the submission, so a model can weaken the
        statement and still pass.  This helper additionally requires the full
        theorem statement (proof removed, canonicalized) to match.

        Disabled by default to stay byte-compatible with the official
        scoring; enable with ``FateXEvaluator(strict_statement=True)``.
        """
        normalized_code = CodeUtil.normalize_headers(
            CodeUtil.sanitize_lean_code(code))
        normalized_formal = CodeUtil.normalize_headers(
            CodeUtil.sanitize_lean_code(formal))
        if not normalized_code or not normalized_formal:
            return False, 'empty code or formal'
        theorems = CodeUtil.extract_components(normalized_formal)['theorems']
        if not theorems:
            return True, ''
        stmt = CodeUtil.remove_proof(theorems[-1])

        def _squash(text: str) -> str:
            return re.sub(r'\s+', ' ', text).strip()

        if _squash(stmt) in _squash(normalized_code):
            return True, ''
        first_line = _squash(stmt)[:120]
        return False, f'theorem statement mismatch: {first_line}'


# ---------------------------------------------------------------------------
# Lean invocation
# ---------------------------------------------------------------------------


def _find_toolchain_lib(lean_bin: str) -> Optional[str]:
    # <toolchain>/bin/lean -> <toolchain>/lib/lean
    lib_dir = osp.join(osp.dirname(osp.dirname(lean_bin)), 'lib', 'lean')
    return lib_dir if osp.isdir(lib_dir) else None


def _discover_lean_path(workspace: str) -> str:
    """Rebuild the LEAN_PATH that ``lake env`` would export.

    Order mirrors lake: workspace build dirs first, then packages, then the
    toolchain core library.
    """
    entries: List[str] = []
    lib = osp.join(workspace, '.lake', 'build', 'lib', 'lean')
    if osp.isdir(lib):
        entries.append(lib)
    packages_dir = osp.join(workspace, '.lake', 'packages')
    if osp.isdir(packages_dir):
        for pkg in sorted(os.listdir(packages_dir)):
            pkg_lib = osp.join(packages_dir, pkg, '.lake', 'build', 'lib',
                               'lean')
            if osp.isdir(pkg_lib):
                entries.append(pkg_lib)
    return os.pathsep.join(entries)


def _read_toolchain_version(workspace: str) -> str:
    path = osp.join(workspace, 'lean-toolchain')
    if osp.isfile(path):
        with open(path, encoding='utf-8') as f:
            first = f.read().strip().splitlines()
        if first:
            return first[0].strip()
    return ''


class LeanVerifier:
    """Runs ``lean --json`` on generated proofs, mirroring FATE-Eval."""

    def __init__(self,
                 lean_home: Optional[str] = None,
                 workspace: Optional[str] = None,
                 lean_bin: Optional[str] = None,
                 lean_path: Optional[str] = None):
        self.lean_home = resolve_lean_home(lean_home)
        self.workspace = workspace or os.environ.get('FATE_LEAN_WORKSPACE')
        if not self.workspace:
            self.workspace = self._pick_workspace()
        self.lean_bin = (lean_bin
                         or os.environ.get('FATE_LEAN_BIN') or osp.join(
                             self.lean_home, 'toolchain', 'bin', 'lean'))
        self.lean_path = (lean_path or os.environ.get('FATE_LEAN_PATH')
                          or self._load_lean_path())
        self._validate()

    def _pick_workspace(self) -> str:
        workspaces = osp.join(self.lean_home, 'workspaces')
        if osp.isdir(workspaces):
            candidates = sorted(d for d in os.listdir(workspaces)
                                if osp.isdir(osp.join(workspaces, d)))
            if candidates:
                return osp.join(workspaces, candidates[-1])
        return workspaces

    def _load_lean_path(self) -> str:
        cached = osp.join(self.lean_home, 'lean_path.txt')
        if osp.isfile(cached):
            with open(cached, encoding='utf-8') as f:
                value = f.read().strip()
            if value:
                return value
        parts = [
            p for p in [
                _discover_lean_path(self.workspace),
                _find_toolchain_lib(self.lean_bin)
            ] if p
        ]
        return os.pathsep.join(parts)

    def _validate(self) -> None:
        if not osp.isfile(self.lean_bin):
            raise FileNotFoundError(
                f'Lean binary not found at {self.lean_bin!r}. Set '
                f'FATE_LEAN_HOME/FATE_LEAN_BIN or place the toolchain under '
                f'$COMPASS_DATA_CACHE/Lean/toolchain/bin/lean.')
        if not osp.isdir(self.workspace):
            raise FileNotFoundError(
                f'Lean workspace not found at {self.workspace!r}. Place the '
                f'built Mathlib workspace under '
                f'$COMPASS_DATA_CACHE/Lean/workspaces/<version>/.')

    def _env(self) -> Dict[str, str]:
        env = {
            'PATH':
            os.pathsep.join([
                osp.dirname(self.lean_bin),
                os.environ.get('PATH', '/usr/local/bin:/usr/bin:/bin'),
            ]),
            'HOME':
            os.environ.get('HOME', '/tmp'),
            'LEAN_PATH':
            self.lean_path,
            'LEAN_SRC_PATH':
            self.workspace,
        }
        toolchain_lib = _find_toolchain_lib(self.lean_bin)
        if toolchain_lib:
            parent_lib = osp.dirname(toolchain_lib)
            env['LD_LIBRARY_PATH'] = os.pathsep.join(
                [parent_lib, os.environ.get('LD_LIBRARY_PATH',
                                            '')]).strip(os.pathsep)
        return env

    def verify(self,
               code: str,
               timeout: int = DEFAULT_TIMEOUT) -> Dict[str, Any]:
        """Compile *code* and report the official ``pass_``/``complete`` flags.

        The code must already have passed :meth:`CodeUtil.static_precheck`.
        """
        start = time.time()
        result: Dict[str, Any] = {
            'pass': False,
            'complete': False,
            'is_timeout': False,
            'system_errors': None,
            'sorries': [],
            'errors': [],
            'warnings': [],
            'verify_time': 0.0,
        }
        if not code:
            result['system_errors'] = 'empty code'
            result['verify_time'] = time.time() - start
            return result

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(mode='w+',
                                             encoding='utf-8',
                                             suffix='.lean',
                                             delete=False) as tmp:
                tmp.write(code + '\r\n\r\n')
                tmp_path = tmp.name
            proc = subprocess.run(
                [self.lean_bin, '--json', tmp_path],
                cwd=self.workspace,
                env=self._env(),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if proc.stderr:
                raise RuntimeError(f'Lean verification failed with error: '
                                   f'{proc.stderr.strip()}')
            messages = []
            for line in proc.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    messages.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f'Failed to validate JSON line: {line}') from exc
        except subprocess.TimeoutExpired:
            result['is_timeout'] = True
            result['system_errors'] = (
                f'Verification timed out after {timeout}s')
            result['verify_time'] = time.time() - start
            return result
        except Exception:
            result['system_errors'] = traceback.format_exc()
            result['verify_time'] = time.time() - start
            return result
        finally:
            if tmp_path and osp.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        errors, sorries, warnings = self._classify_messages(messages)
        result['errors'] = errors
        result['sorries'] = sorries
        result['warnings'] = warnings

        result['pass'] = not result['errors']
        result['complete'] = (result['pass'] and not result['sorries']
                              and not any('failed' in w['data']
                                          for w in result['warnings']))
        result['verify_time'] = time.time() - start
        return result

    @staticmethod
    def _classify_messages(messages: List[Dict[str, Any]]):
        """Split Lean diagnostics into errors / sorries / warnings.

        The upstream check is ``severity == 'sorry'`` or the literal
        ``declaration uses 'sorry'`` (single quotes, Lean <= 4.19).  Lean
        4.28 emits ``declaration uses `sorry``` with backticks and
        ``kind == 'hasSorry'``, so all of these are accepted; otherwise a
        model that echoes the statement verbatim would be scored as a
        completed proof.
        """
        errors: List[Dict[str, Any]] = []
        sorries: List[Dict[str, Any]] = []
        warnings: List[Dict[str, Any]] = []
        for msg in messages:
            severity = msg.get('severity', '')
            kind = msg.get('kind', '')
            data = msg.get('data', '') or ''
            entry = {
                'severity': severity,
                'data': data,
                'caption': msg.get('caption', ''),
                'pos': msg.get('pos'),
                'end_pos': msg.get('endPos'),
            }
            is_sorry = (severity == 'sorry' or kind == 'hasSorry'
                        or "declaration uses 'sorry'" in data
                        or 'declaration uses `sorry`' in data)
            if severity == 'error':
                errors.append(entry)
            elif is_sorry:
                sorries.append(entry)
            elif severity == 'warning':
                warnings.append(entry)
            # `information` and unknown severities are ignored.
        return errors, sorries, warnings

    def batch_verify(
            self,
            codes: List[str],
            timeout: int = DEFAULT_TIMEOUT,
            max_workers: Optional[int] = None) -> List[Dict[str, Any]]:
        if max_workers is None:
            max_workers = DEFAULT_MAX_WORKERS
        # Lean is launched as a subprocess, so threads are enough (the GIL is
        # released while waiting) and avoid pickling costs of a process pool.
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            return list(
                executor.map(lambda c: self.verify(c, timeout=timeout), codes))


def code_fingerprint(code: str) -> str:
    return hashlib.sha1(code.encode('utf-8')).hexdigest()


# ---------------------------------------------------------------------------
# pass@k (Chen et al. 2021 unbiased estimator)
# ---------------------------------------------------------------------------


def estimate_pass_at_k(num_samples: int, num_correct: int, k: int) -> float:
    """1 - C(n-c, k) / C(n, k), computed stably."""
    if k > num_samples:
        return 0.0
    if num_samples - num_correct < k:
        return 1.0
    import math
    return 1.0 - math.comb(num_samples - num_correct, k) / math.comb(
        num_samples, k)


def schedule_k_values(n: int) -> List[int]:
    """Powers of two up to n, plus n itself (same as the official script)."""
    ks = [2**i for i in range(20) if 2**i <= n]
    if n > 0 and n not in ks:
        ks.append(n)
    return sorted(set(ks))
