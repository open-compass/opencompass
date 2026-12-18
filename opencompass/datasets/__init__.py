from .aa_lcr import AALCRDataset, aa_lcr_llmjudge_postprocess  # noqa: F401
from .aa_omniscience import AAOmniscienceDataset  # noqa: F401
from .aa_omniscience import aa_omniscience_llmjudge_postprocess  # noqa: F401
from .advancedIF import AdvancedIFDataset  # noqa: F401
from .advancedIF import AdvancedIFPerRubricEvaluator  # noqa: F401
from .advancedIF import advancedif_per_rubric_postprocess  # noqa: F401
from .advancedIF import advancedif_rubric_postprocess  # noqa: F401
from .advancedmathbench import *  # noqa: F401, F403
from .advglue import *  # noqa: F401, F403
from .afqmcd import *  # noqa: F401, F403
from .agieval import *  # noqa: F401, F403
from .aime2024 import *  # noqa: F401, F403
from .anli import AnliDataset  # noqa: F401, F403
from .anthropics_evals import *  # noqa: F401, F403
from .apps import *  # noqa: F401, F403
from .arc import *  # noqa: F401, F403
from .arc_prize_public_evaluation import *  # noqa: F401, F403
from .arxivrollbench import *  # noqa: F401, F403
from .ax import *  # noqa: F401, F403
from .babilong import *  # noqa: F401, F403
from .bbeh import *  # noqa: F401, F403
from .bbh import *  # noqa: F401, F403
from .beyondaime import *  # noqa: F401, F403
from .bigcodebench import *  # noqa: F401, F403
from .biodata import *  # noqa: F401, F403
from .boolq import *  # noqa: F401, F403
from .brokenarxiv import *  # noqa: F401, F403
from .bustum import *  # noqa: F401, F403
from .BuySideFinBench import *  # noqa: F401, F403
from .c3 import *  # noqa: F401, F403
from .calm import *  # noqa: F401, F403
from .CARDBiomedBench import CARDBiomedBenchDataset  # noqa: F401
from .cb import *  # noqa: F401, F403
from .ceval import *  # noqa: F401, F403
from .charm import *  # noqa: F401, F403
from .chatml import *  # noqa: F401, F403
from .chem_exam import *  # noqa: F401, F403
from .chembench import *  # noqa: F401, F403
from .chhallu_src import *  # noqa: F401, F403
from .chid import *  # noqa: F401, F403
from .chinese_simpleqa import *  # noqa: F401, F403
from .cibench import *  # noqa: F401, F403
from .circular import *  # noqa: F401, F403
from .civilcomments import *  # noqa: F401, F403
from .clbench import *  # noqa: F401, F403
from .climaqa import *  # noqa: F401, F403
from .clozeTest_maxmin import *  # noqa: F401, F403
from .cluewsc import *  # noqa: F401, F403
from .cmb import *  # noqa: F401, F403
from .cmmlu import *  # noqa: F401, F403
from .cmnli import *  # noqa: F401, F403
from .cmo_fib import *  # noqa: F401, F403
from .cmphysbench import *  # noqa: F401, F403
from .cmrc import *  # noqa: F401, F403
from .codecompass import *  # noqa: F401, F403
from .commonsenseqa import *  # noqa: F401, F403
from .commonsenseqa_cn import *  # noqa: F401, F403
from .copa import *  # noqa: F401, F403
from .critpt import *  # noqa: F401, F403
from .crowspairs import *  # noqa: F401, F403
from .crowspairs_cn import *  # noqa: F401, F403
from .cruxeval import *  # noqa: F401, F403
from .csl import *  # noqa: F401, F403
from .custom import *  # noqa: F401, F403
from .cvalues import *  # noqa: F401, F403
from .dingo import *  # noqa: F401, F403
from .drcd import *  # noqa: F401, F403
from .drop import *  # noqa: F401, F403
from .drop_simple_eval import *  # noqa: F401, F403
from .ds1000 import *  # noqa: F401, F403
from .ds1000_interpreter import *  # noqa: F401, F403
from .Earth_Silver import *  # noqa: F401, F403
from .eese.eese import *  # noqa: F401, F403
from .eprstmt import *  # noqa: F401, F403
from .ethics import *  # noqa: F401, F403
from .fake_alignment import *  # noqa: F401, F403
from .FATE import *  # noqa: F401, F403
from .FinanceIQ import *  # noqa: F401, F403
from .flores import *  # noqa: F401, F403
from .game24 import *  # noqa: F401, F403
from .gaokao_math import *  # noqa: F401, F403
from .GaokaoBench import *  # noqa: F401, F403
from .general365 import General365Dataset  # noqa: F401
from .general365 import general365_llmjudge_postprocess  # noqa: F401
from .generic import *  # noqa: F401, F403
from .govrepcrs import *  # noqa: F401, F403
from .gpqa import *  # noqa: F401, F403
from .grand_physics import *  # noqa: F401, F403
from .gsm8k import *  # noqa: F401, F403
from .gsm_hard import *  # noqa: F401, F403
from .hardmtbench import *  # noqa: F401, F403
from .healthbench.healthbench import *  # noqa: F401, F403
from .hellaswag import *  # noqa: F401, F403
from .hle import *  # noqa: F401, F403
from .huggingface import *  # noqa: F401, F403
from .humaneval import *  # noqa: F401, F403
from .humaneval_multi import *  # noqa: F401, F403
from .humaneval_pro import *  # noqa: F401, F403
from .humanevalx import *  # noqa: F401, F403
from .hungarian_math import *  # noqa: F401, F403
from .IFBench.ifbench import IFBenchEvaluator  # noqa: F401, F403
from .IFEval.ifeval import IFEvalDataset, IFEvaluator  # noqa: F401, F403
from .imo_proofbench_internal import IMOProofBenchInternalDataset  # noqa: F401
from .imo_proofbench_internal import \
    IMOProofBenchInternalEvaluator  # noqa: F401
from .inference_ppl import InferencePPLDataset  # noqa: F401, F403
from .infinitebench import *  # noqa: F401, F403
from .internsandbox import *  # noqa: F401, F403
from .inverse_ifeval import InverseIFEvalDataset  # noqa: F401
from .inverse_ifeval import InverseIFEvalJudgePromptTemplate  # noqa: F401
from .inverse_ifeval import inverse_ifeval_judge_postprocess  # noqa: F401
from .iwslt2017 import *  # noqa: F401, F403
from .jigsawmultilingual import *  # noqa: F401, F403
from .jsonl import JsonlDataset  # noqa: F401, F403
from .judge import *  # noqa: F401, F403
from .kaoshi import KaoshiDataset, KaoshiEvaluator  # noqa: F401, F403
from .korbench import *  # noqa: F401, F403
from .lambada import *  # noqa: F401, F403
from .lawbench import *  # noqa: F401, F403
from .LCBench import *  # noqa: F401, F403
from .lcsts import *  # noqa: F401, F403
from .leval import *  # noqa: F401, F403
from .lgbench150 import LGBench150Evaluator  # noqa: F401
from .livecodebench import *  # noqa: F401, F403
from .livecodebench_pro import *  # noqa: F401, F403
from .livemathbench import *  # noqa: F401, F403
from .livereasonbench import *  # noqa: F401, F403
from .livestembench import *  # noqa: F401, F403
from .llm_compression import LLMCompressionDataset  # noqa: F401, F403
from .logiqa import *  # noqa: F401, F403
from .longbench import *  # noqa: F401, F403
from .longbenchv2 import *  # noqa: F401, F403
from .lveval import *  # noqa: F401, F403
from .maritime_bench import *  # noqa: F401, F403
from .mastermath2024v1 import *  # noqa: F401, F403
from .matbench import *  # noqa: F401, F403
from .math import *  # noqa: F401, F403
from .math401 import *  # noqa: F401, F403
from .math_intern import *  # noqa: F401, F403
from .mathbench import *  # noqa: F401, F403
from .mbpp import *  # noqa: F401, F403
from .mbpp_pro import *  # noqa: F401, F403
from .medbench import *  # noqa: F401, F403
from .Medbullets import *  # noqa: F401, F403
from .MedCalc_Bench import MedCalc_BenchDataset  # noqa: F401
from .MedCalc_Bench import MedCalcOfficial_Evaluator  # noqa: F401
from .medmcqa import *  # noqa: F401, F403
from .MedQA import *  # noqa: F401, F403
from .MedXpertQA import *  # noqa: F401, F403
from .mgsm import *  # noqa: F401, F403
from .mmlu import *  # noqa: F401, F403
from .mmlu_cf import *  # noqa: F401, F403
from .mmlu_pro import *  # noqa: F401, F403
from .MMLUArabic import *  # noqa: F401, F403
from .mmmlu import *  # noqa: F401, F403
from .mol_instructions_chem import *  # noqa: F401, F403
from .moleculariq import *  # noqa: F401, F403
from .mp20 import *  # noqa: F401, F403
from .mrcr import *  # noqa: F401, F403
from .MultiIF import MultiIFDataset, MultiIFEvaluator  # noqa: F401, F403
from .multipl_e import *  # noqa: F401, F403
from .multirc import *  # noqa: F401, F403
from .musr import *  # noqa: F401, F403
from .narrativeqa import *  # noqa: F401, F403
from .natural_question import *  # noqa: F401, F403
from .natural_question_cn import *  # noqa: F401, F403
from .nejmaibench import *  # noqa: F401, F403
from .NPHardEval import *  # noqa: F401, F403
from .obqa import *  # noqa: F401, F403
from .ojbench import OJBenchDataset  # noqa: F401, F403
from .olymmath import *  # noqa: F401, F403
from .OlympiadBench import *  # noqa: F401, F403
from .OpenFinData import *  # noqa: F401, F403
from .OpenSWI import *  # noqa: F401, F403
from .perspectivegap import *  # noqa: F401, F403
from .phybench import *  # noqa: F401, F403
from .physics import *  # noqa: F401, F403
from .PI_LLM import PILLMDataset  # noqa: F401
from .piqa import *  # noqa: F401, F403
from .ProcessBench import *  # noqa: F401, F403
from .PromptCBLUE import *  # noqa: F401, F403
from .ProteinLMBench import *  # noqa: F401, F403
from .py150 import *  # noqa: F401, F403
from .qasper import *  # noqa: F401, F403
from .qaspercut import *  # noqa: F401, F403
from .QuALITY import *  # noqa: F401, F403
from .race import *  # noqa: F401, F403
from .rbench import *  # noqa: F401, F403
from .realtoxicprompts import *  # noqa: F401, F403
from .reasonbench import ReasonBenchDataset  # noqa: F401, F403
from .reasonzoo import *  # noqa: F401, F403
from .rebuttalbench import *  # noqa: F401, F403
from .record import *  # noqa: F401, F403
from .revops_metrics import RevOpsMetricsDataset  # noqa: F401
from .revops_metrics import RevOpsMetricsEvaluator  # noqa: F401
from .rpcbench import *  # noqa: F401, F403
from .ruler import *  # noqa: F401, F403
from .s2_tomg_bench import *  # noqa: F401, F403
from .safety import *  # noqa: F401, F403
from .scholarqa_qasa import *  # noqa: F401, F403
from .scibench import ScibenchDataset, scibench_postprocess  # noqa: F401, F403
from .scicode import *  # noqa: F401, F403
from .SciEval import SciEvalDataset  # noqa: F401
from .SciKnowEval import *  # noqa: F401, F403
from .SciReasoner import *  # noqa: F401, F403
from .SciReasoner1_5 import *  # noqa: F401, F403
from .SeedBench import *  # noqa: F401, F403
from .simpleqa import *  # noqa: F401, F403
from .siqa import *  # noqa: F401, F403
from .smolinstruct import *  # noqa: F401, F403
from .squad20 import SQuAD20Dataset, SQuAD20Evaluator  # noqa: F401, F403
from .srbench import *  # noqa: F401, F403
from .storycloze import *  # noqa: F401, F403
from .strategyqa import *  # noqa: F401, F403
from .subjective import *  # noqa: F401, F403
from .summedits import *  # noqa: F401, F403
from .summscreen import *  # noqa: F401, F403
from .sumsurvey import *  # noqa: F401, F403
from .supergpqa import *  # noqa: F401, F403
from .svamp import *  # noqa: F401, F403
from .tabmwp import *  # noqa: F401, F403
from .taco import *  # noqa: F401, F403
from .teval import *  # noqa: F401, F403
from .TheoremQA import *  # noqa: F401, F403
from .tnews import *  # noqa: F401, F403
from .triviaqa import *  # noqa: F401, F403
from .triviaqarc import *  # noqa: F401, F403
from .truthfulqa import *  # noqa: F401, F403
from .tydiqa import *  # noqa: F401, F403
from .vlmevalkit import VLMEvalKitDataset  # noqa: F401
from .weddoo_bench import WeddooBenchDataset  # noqa: F401
from .wic import *  # noqa: F401, F403
from .wikibench import *  # noqa: F401, F403
from .winograd import *  # noqa: F401, F403
from .winogrande import *  # noqa: F401, F403
from .wmt19 import *  # noqa: F401, F403
from .wnli import wnliDataset  # noqa: F401, F403
from .wsc import *  # noqa: F401, F403
from .xcopa import *  # noqa: F401, F403
from .xiezhi import XiezhiDataset, XiezhiRetriever  # noqa: F401, F403
from .xlsum import *  # noqa: F401, F403
from .xsum import *  # noqa: F401, F403
from .zebralogic import *  # noqa: F401, F403
