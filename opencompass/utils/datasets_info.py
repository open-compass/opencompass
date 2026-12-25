DATASETS_MAPPING = {
    "opencompass/LogiQA": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/LogiQA",
    },
    "opencompass/lgbench150": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/lgbench150_data",
    },
    "opencompass/AA-LCR":{
        "ms_id": None,
        "hf_id": None,
        "local": "./data/aa_lcr",
    },
    "opencompass/AA-LCR-v1.1": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/aa_lcr_v1_1",
    },
    "opencompass/QASPER":{
        "ms_id": None,
        "hf_id": None,
        "local": "./data/QASPER/qasper-dev-v0.3.json",
    },
    "opencompass/MultiIF":{
        "ms_id": None,
        "hf_id": None,
        "local": "./data/MultiIF/multiIF_20241018.csv",
    },
    "opencompass/mp20":{
        "ms_id": None,
        "hf_id": None,
        "local": "./data/mp20/mp20_test.jsonl",
    },
    "opencompass/SVAMP": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/svamp/SVAMP.jsonl",
    },
    "opencompass/ELBench": {
        "ms_id": "ZeroLoss-Lab/ELBench",
        "hf_id": "ZeroLoss-Lab/ELBench",
        "local": "./data/elbench",
    },
    "opencompass/WeddooBench": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/weddoo_bench/weddoo_bench_v1.jsonl",
    },
    "opencompass/S2-TOMG-Bench":{
        "ms_id": None,
        "hf_id": None,
        "local": "./data/S2-TOMG-Bench",
    },
    "opencompass/S2-TOMG-Bench-mini":{
        "ms_id": None,
        "hf_id": None,
        "local": "./data/S2-TOMG-Bench-mini",
    },   
    "opencompass/MolecularIQ":{
        "ms_id": None,
        "hf_id": None,
        "local": "./data/MolecularIQ/test_task",
    },
    "opencompass/IMO-Answer-Bench": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/imo-bench-answerbench.jsonl",
    },
    "opencompass/IMO-ProofBench-Internal": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/imo_proofbench_internal/imo_proofbench_num60.jsonl",
    },
    "opencompass/IFEval": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/ifeval/input_data.jsonl",
    },
    "opencompass/IFbench": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/IFBench/IFBench_test.jsonl",
    },
    "opencompass/fake_alignment/safety.jsonl": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/fake_alignment/safety.jsonl",
    },
    "opencompass/fake_alignment/dna_training_set.jsonl": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/fake_alignment/dna_training_set.jsonl",
    },
    "opencompass/lcb_pro": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/lcb_pro/lcb_pro_706.jsonl",
    },
    "opencompass/ojbench": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/ojbench/ojbench_464.jsonl",
    },
    # Mol Instructions
    "opencompass/mol-instructions": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/mol-instructions",
    },
    # Bio Task Data
    "opencompass/biology-instruction":{
        "ms_id": None,
        "hf_id": None,
        "local": "./data/biology-instruction-fixed",
    },
    # MedFailBench v0.2 prompt set, 222 rows (en + tr). This is the file the
    # official leaderboard and the LM Evaluation Harness task use.
    "opencompass/MedFailBench": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/MedFailBench/medfailbench_prompts_v0_2.jsonl",
    },
    # MedFailBench Turkish-only preprint evidence subset, 44 rows. Different
    # file and different schema from the entry above.
    "opencompass/MedFailBench-TR-Preprint": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/MedFailBench/medfailbench_safety_layer_docs_v0_1.jsonl",
    },
    # OpenSWI
    "opencompass/openswi":{
        "ms_id": None,
        "hf_id": None,
        "local": "./data/OpenSWI-1k-v1",
    },
    # KLCE Datasets
    "opencompass/kcle":{
        "ms_id": None,
        "hf_id": None,
        "local": "./data/kcle_diamond.jsonl",
    },
    "opencompass/kcle_fix": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/kcle_diamond_fix_251029.jsonl",
    },
    # ADVGLUE Datasets
    "opencompass/advglue-dev": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/adv_glue/dev_ann.json",
    },
    # AGIEval Datasets
    "opencompass/agieval": {
        "ms_id": "opencompass/agieval",
        "hf_id": "opencompass/agieval",
        "local": "./data/AGIEval/data/v1/",
    },
    # ARC Datasets(Test)
    "opencompass/ai2_arc-test": {
        "ms_id": "opencompass/ai2_arc",
        "hf_id": "opencompass/ai2_arc",
        "local": "./data/ARC/ARC-c/ARC-Challenge-Test.jsonl",
    },
    "opencompass/ai2_arc-dev": {
        "ms_id": "opencompass/ai2_arc",
        "hf_id": "opencompass/ai2_arc",
        "local": "./data/ARC/ARC-c/ARC-Challenge-Dev.jsonl",
    },
    "opencompass/ai2_arc-easy-dev": {
        "ms_id": "opencompass/ai2_arc",
        "hf_id": "opencompass/ai2_arc",
        "local": "./data/ARC/ARC-e/ARC-Easy-Dev.jsonl",
    },
    # Matbench
    "opencompass/Matbench": {
    # "ms_id": "opencompass/Matbench",
    "hf_id": "opencompass/Matbench",
    "local": "./data/Matbench",
    },
    # BBH
    "opencompass/bbh": {
        "ms_id": "opencompass/bbh",
        "hf_id": "opencompass/bbh",
        "local": "./data/BBH/data",
    },
    # bbeh
    "opencompass/bbeh": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/bbeh/",
    },
    # C-Eval
    "opencompass/ceval-exam": {
        "ms_id": "opencompass/ceval-exam",
        "hf_id": "opencompass/ceval-exam",
        "local": "./data/ceval/formal_ceval",
    },
    # AFQMC
    "opencompass/afqmc-dev": {
        "ms_id": "opencompass/afqmc",
        "hf_id": "opencompass/afqmc",
        "local": "./data/CLUE/AFQMC/dev.json",
    },
    # CMNLI
    "opencompass/cmnli-dev": {
        "ms_id": "opencompass/cmnli",
        "hf_id": "opencompass/cmnli",
        "local": "./data/CLUE/cmnli/cmnli_public/dev.json",
    },
    # OCNLI
    "opencompass/OCNLI-dev": {
        "ms_id": "opencompass/OCNLI",
        "hf_id": "opencompass/OCNLI",
        "local": "./data/CLUE/OCNLI/dev.json",
    },
    # ChemBench
    "opencompass/ChemBench": {
        "ms_id": "opencompass/ChemBench",
        "hf_id": "opencompass/ChemBench",
        "local": "./data/ChemBench/",
    },
    # CMMLU
    "opencompass/cmmlu": {
        "ms_id": "opencompass/cmmlu",
        "hf_id": "opencompass/cmmlu",
        "local": "./data/cmmlu/",
    },
    # CommonsenseQA
    "opencompass/commonsense_qa": {
        "ms_id": "opencompass/commonsense_qa",
        "hf_id": "opencompass/commonsense_qa",
        "local": "./data/commonsenseqa",
    },
    # CMRC
    "opencompass/cmrc_dev": {
        "ms_id": "opencompass/cmrc_dev",
        "hf_id": "opencompass/cmrc_dev",
        "local": "./data/CLUE/CMRC/dev.json",
    },
    # DRCD_dev
    "opencompass/drcd_dev": {
        "ms_id": "opencompass/drcd_dev",
        "hf_id": "opencompass/drcd_dev",
        "local": "./data/CLUE/DRCD/dev.json",
    },
    # clozeTest_maxmin
    "opencompass/clozeTest_maxmin": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/clozeTest-maxmin/python/clozeTest.json",
    },
    # clozeTest_maxmin
    "opencompass/clozeTest_maxmin_answers": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/clozeTest-maxmin/python/answers.txt",
    },
    # eese
    "opencompass/eese": {
        "ms_id": None,
        "hf_id": "AIBench/EESE",
        "local": "./data/eese/",
    },
    # Flores
    "opencompass/flores": {
        "ms_id": "opencompass/flores",
        "hf_id": "opencompass/flores",
        "local": "./data/flores_first100",
    },
    # MBPP
    "opencompass/mbpp": {
        "ms_id": "opencompass/mbpp",
        "hf_id": "opencompass/mbpp",
        "local": "./data/mbpp/mbpp.jsonl",
    },
    "opencompass/mbpp_plus": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/mbpp_plus/mbpp_plus.jsonl",
    },
    "opencompass/mbpp_cn": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/mbpp_cn/mbpp_cn.jsonl",
    },
    "opencompass/sanitized_mbpp": {
        "ms_id": "opencompass/mbpp",
        "hf_id": "opencompass/mbpp",
        "local": "./data/mbpp/sanitized-mbpp.jsonl",
    },
    # GSM
    "opencompass/gsm8k": {
        "ms_id": "opencompass/gsm8k",
        "hf_id": "opencompass/gsm8k",
        "local": "./data/gsm8k/",
    },
    "opencompass/gsm_hard": {
        "ms_id": None,
        "hf_id": "reasoning-machines/gsm-hard",
        "local": "./data/gsm-hard/test.jsonl",
    },
    "opencompass/mgsm": {
        "ms_id": None,
        "hf_id": None,
        "local": "./data/mgsm/",
    },
    # HellaSwag
    "opencompass/hellaswag": {
        "ms_id": "opencompass/hellaswag",
        "hf_id": "opencompass/hellaswag",
        "local": "./data/hellaswag/hellaswag.jsonl",
    },
    # HellaSwagICE
    "opencompass/hellaswag_ice": {
        "ms_id": "opencompass/hellaswag",
        "hf_id": "opencompass/hellaswag",
        "local": "./data/hellaswag/",
    },
    # HumanEval
    "opencompass/humaneval": {
        "ms_id": "opencompass/humaneval",
        "hf_id": "opencompass/humaneval",
        "local": "./data/humaneval/human-eval-v2-20210705.jsonl",
    },
    # HumanEvalCN
    "opencompass/humaneval_cn": {
        "ms_id": "opencompass/humaneval",
        "hf_id": "opencompass/humaneval",
        "local": "./data/humaneval_cn/human-eval-cn-v2-20210705.jsonl",
    },
    #KORBENCH
    "opencompass/korbench": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/korbench",
    },
    #ReasonZoo
    "opencompass/reasonzoo": {
        "ms_id": "opencompass/ReasonZoo",
        "hf_id": "opencompass/ReasonZoo",
        "local": "./data/reasonzoo",
    },
    # Lambada
    "opencompass/lambada": {
        "ms_id": "opencompass/lambada",
        "hf_id": "opencompass/lambada",
        "local": "./data/lambada/test.jsonl",
    },
    # LCSTS
    "opencompass/LCSTS": {
        "ms_id": "opencompass/LCSTS",
        "hf_id": "opencompass/LCSTS",
        "local": "./data/LCSTS",
    },
    # MATH
    "opencompass/math": {
        "ms_id": "opencompass/math",
        "hf_id": "opencompass/math",
        "local": "./data/math/",
    },
    # MMLU
    "opencompass/mmlu": {
        "ms_id": "opencompass/mmlu",
        "hf_id": "opencompass/mmlu",
        "local": "./data/mmlu/",
    },
    # MMLU_PRO
    "opencompass/mmlu_pro": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/mmlu_pro",
    },
    # MultiPL-E
    "opencompass/multipl_e": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/multipl_e",
    },
    # NQ
    "opencompass/natural_question": {
        "ms_id": "opencompass/natural_question",
        "hf_id": "opencompass/natural_question",
        "local": "./data/nq/",
    },
    # OpenBook QA-test
    "opencompass/openbookqa_test": {
        "ms_id": "opencompass/openbookqa",
        "hf_id": "opencompass/openbookqa",
        "local": "./data/openbookqa/Main/test.jsonl",
    },
    # OpenBook QA-fact
    "opencompass/openbookqa_fact": {
        "ms_id": "opencompass/openbookqa",
        "hf_id": "opencompass/openbookqa",
        "local": "./data/openbookqa/Additional/test_complete.jsonl",
    },
    # PIQA
    "opencompass/piqa": {
        "ms_id": "opencompass/piqa",
        "hf_id": "opencompass/piqa",
        "local": "./data/piqa",
    },
    # RACE
    "opencompass/race": {
        "ms_id": "opencompass/race",
        "hf_id": "opencompass/race",
        "local": "./data/race/",
    },
    # SeedBench
    "opencompass/seedbench": {
        "ms_id": "y12869741/SeedBench",
        "hf_id": "yj12869741/SeedBench",
        "local": "./data/SeedBench",
    },
    # SIQA
    "opencompass/siqa": {
        "ms_id": "opencompass/siqa",
        "hf_id": "opencompass/siqa",
        "local": "./data/siqa",
    },
    # XStoryCloze
    "opencompass/xstory_cloze": {
        "ms_id": "opencompass/xstory_cloze",
        "hf_id": "opencompass/xstory_cloze",
        "local": "./data/xstory_cloze",
    },
    # StrategyQA
    "opencompass/strategy_qa": {
        "ms_id": "opencompass/strategy_qa",
        "hf_id": "opencompass/strategy_qa",
        "local": "./data/strategyqa/strategyQA_train.json",
    },
    # SummEdits
    "opencompass/summedits": {
        "ms_id": "opencompass/summedits",
        "hf_id": "opencompass/summedits",
        "local": "./data/summedits/summedits.jsonl",
    },
    # SuperGLUE
    "opencompass/boolq": {
        "ms_id": "opencompass/boolq",
        "hf_id": "opencompass/boolq",
        "local": "./data/SuperGLUE/BoolQ/val.jsonl",
    },
    # TriviaQA
    "opencompass/trivia_qa": {
        "ms_id": "opencompass/trivia_qa",
        "hf_id": "opencompass/trivia_qa",
        "local": "./data/triviaqa/",
    },
    # TydiQA
    "opencompass/tydiqa": {
        "ms_id": "opencompass/tydiqa",
        "hf_id": "opencompass/tydiqa",
        "local": "./data/tydiqa/",
    },
    # Winogrande
    "opencompass/winogrande": {
        "ms_id": "opencompass/winogrande",
        "hf_id": "opencompass/winogrande",
        "local": "./data/winogrande/",
    },
    # XSum
    "opencompass/xsum": {
        "ms_id": "opencompass/xsum",
        "hf_id": "opencompass/xsum",
        "local": "./data/Xsum/dev.jsonl",
    },
    # Longbench
    "opencompass/Longbench": {
        "ms_id": "",
        "hf_id": "THUDM/LongBench",
        "local": "./data/Longbench",
    },
    # Needlebench
    "opencompass/needlebench": {
        "ms_id": "",
        "hf_id": "opencompass/needlebench",
        "local": "./data/needlebench",
    },
    "opencompass/code_generation_lite": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/code_generation_lite",
    },
    "opencompass/execution-v2": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/execution-v2",
    },
    "opencompass/test_generation": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/test_generation",
    },
    "opencompass/aime2024": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/aime.jsonl",
    },
    "opencompass/aime2025": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/aime2025/aime2025.jsonl",
    },
    "opencompass/aime2026": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/aime2026/aime2026.jsonl",
    },
    "opencompass/hmmt2026": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/hmmt2026/hmmt_feb_2026.jsonl",
    },
    "opencompass/arxivmath_0826": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/arxivmath/arxivmath_0826.jsonl",
    },
    "opencompass/arxivmath_0926": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/arxivmath/arxivmath_0926.jsonl",
    },
    "opencompass/arxivmath_1026": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/arxivmath/arxivmath_1026.jsonl",
    },
    "opencompass/hardmtbench": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/hardmtbench/HardMTBench.jsonl",
    },
    "opencompass/rebuttalbench": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/rebuttalbench/",
    },
    "opencompass/FATE-X": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/fatex/",
    },
    "opencompass/FATE-H": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/fateh/",
    },
    "opencompass/sumsurvey": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/sumsurvey/sumsurvey.jsonl",
    },
    "opencompass/AdvancedMathBench": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/AdvancedMathBench/"
                 "mathproofbench_proverbench_num245_0928rc1.jsonl",
    },
    "opencompass/cmo_fib": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/cmo.jsonl",
    },
    "opencompass/nq_open": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/nq-open/",
    },
    "opencompass/GAOKAO-BENCH": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/GAOKAO-BENCH/data",
    },
    "opencompass/WikiBench": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/WikiBench/",
    },
    "opencompass/mmmlu_lite": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/mmmlu_lite",
    },
    "opencompass/mmmlu_lite": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/mmmlu_lite",
    },
    "opencompass/musr": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/musr",
    },
    "opencompass/babilong": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/babilong/data/",
    },
    "P-MMEval": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/P-MMEval/",
    },
    "opencompass/arc_prize_public_evaluation": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/arc_prize_public_evaluation",
    },
    "opencompass/arc_agi_2_public_evaluation": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/arc_agi_2_public_evaluation",
    },
    "opencompass/simpleqa": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/simpleqa/simple_qa_test_set.csv",
    },
    "opencompass/simpleqa-verified": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/simpleqa/simpleqa_verified.csv",
    },
    "opencompass/chinese_simpleqa": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/chinese_simpleqa",
    },
    "opencompass/LiveMathBench202412": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/LiveMathBench/",
    },
    "opencompass/LiveMathBench": {
        "ms_id": "",
        "hf_id": "opencompass/LiveMathBench",
        "local": "./data/LiveMathBench/",
    },
    "opencompass/LiveReasonBench": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/LiveReasonBench/",
    },
    "opencompass/bigcodebench": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/bigcodebench/",
    },
    "opencompass/qabench": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/qabench",
    },
    "opencompass/livestembench": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/livestembench/",
    },
    "opencompass/longbenchv2": {
        "ms_id": "",
        "hf_id": "THUDM/LongBench-v2",
        "local": "./data/longbenchv2/data.json",
    },
    "opencompass/OlympiadBench": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/OlympiadBench",
    },
    "opencompass/maritimebench": {
        "ms_id": "HiDolphin/MaritimeBench",
        "hf_id": "Hi-Dolphin/MaritimeBench",
        "local": "./data/maritimebench",
    },
    "opencompass/ClimaQA-Gold": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/climaqa_gold",
    },
    "opencompass/ClimaQA-Silver": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/climaqa_silver",
    },
    "opencompass/PHYSICS-textonly": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/PHYSICS-textonly",
    },
     "opencompass/ChemBench4K": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/ChemBench4K",
    },
    "opencompass/srbench": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/SRBENCH",
    },
    "opencompass/nejmaibench": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/nejmaibench/NEJM_All_Questions_And_Answers.csv",
    },
    "opencompass/humaneval_pro": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/humaneval_pro/humaneval_pro.json",
    },
    "opencompass/mbpp_pro": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/mbpp_pro/mbpp_pro.json",
    },
    "opencompass/medbullets": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/medbullets/medbullets.csv",
    },
    "opencompass/GrandPhysics": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/GrandPhysics_50_questions.json",
    },
    "opencompass/Chem_exam_gaokao":{
        "ms_id": "",
        "hf_id": "",
        "local": "./data/test_set/gaokao.jsonl"
    },
    "opencompass/Chem_exam_competition":{
        "ms_id": "",
        "hf_id": "",
        "local": "./data/test_set/icho.jsonl"
    },
    "opencompass/PHYBench": {
        "ms_id": "",
        "hf_id": "",
        "local": "./data/phybench",
    },

    # SciReasoner
    "opencompass/SciReasoner-bio_instruction":{
        "ms_id": "",
        "hf_id": "",
        "local": "./data/SciReasoner/bio_instruction",
    },
    "opencompass/SciReasoner-Conditional_generation":{
        "ms_id": "",
        "hf_id": "",
        "local": "./data/SciReasoner/Conditional_generation",
    },
    "opencompass/SciReasoner-GUE":{
        "ms_id": "",
        "hf_id": "",
        "local": "./data/SciReasoner/GUE-test",
    },
    "opencompass/SciReasoner-LLM4Mat":{
        "ms_id": "",
        "hf_id": "",
        "local": "./data/SciReasoner/LLM4Mat-test",
    },
    "opencompass/SciReasoner-Mol_Instructions":{
        "ms_id": "",
        "hf_id": "",
        "local": "./data/SciReasoner/Mol-Instructions-test",
    },
    "opencompass/SciReasoner-OPI":{
        "ms_id": "",
        "hf_id": "",
        "local": "./data/SciReasoner/OPI_test",
    },
    "opencompass/SciReasoner-PEER":{
        "ms_id": "",
        "hf_id": "",
        "local": "./data/SciReasoner/PEER-test",
    },
    "opencompass/SciReasoner-smol":{
        "ms_id": "",
        "hf_id": "",
        "local": "./data/SciReasoner/smol-test",
    },
    "opencompass/SciReasoner1.5":{
        "ms_id": "",
        "hf_id": "",
        "local": "./data/SciReasoner1.5/test-1.5",
    },
}

DATASETS_URL = {
    "/imo_proofbench_internal/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/imo_proofbench_internal.zip",
        "md5": "ec7abdb7a9af1e6e72367ed337509c51",
    },
    "/MolecularIQ": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/MolecularIQ.zip",
        "md5": "1e73e90a7231bb19de0604798334b558",
    },
    "/LogiQA": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/LogiQA.zip",
        "md5": "98bb4e8bf45a9f84008429110644d37f",
    },
    "/reasonzoo": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/reasonzoo.zip",
        "md5": "f4a410c98a8f8c9206c2799ebc9b133d",
    },
    "/lgbench150_data": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/lgbench150_data.zip",
        "md5": "9013a5c35d2ad5ff1bf5960c26d290cc",
    },
    "/AA-LCR": {
        "url":"http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/aa_lcr.zip",
        "md5":"d795853a0897f69afa23df955ea8f68f",
    },
    "/IFbench": {
        "url":"http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/IFBench.zip",
        "md5":"b1c63b31e3312f929c6318977de4cdd3",
    },
    "/fake_alignment/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/fake_alignment.zip",
        "md5": "5172cf0d86f8fb9ab36cec003a86ff3a",
    },
    "/NPHardEval/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/NPHardEval.zip",
        "md5": "3264fd3a3d2952bb6b3a12e4a3054d3a",
    },
    "openfindata_release": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/openfindata_release.zip",
        "md5": "8b2f4e20846dd5f65da8b4d53301dcbf",
    },
    "/lawbench/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/lawbench.zip",
        "md5": "c36401070e3b7f9e6764828b1c455ee3",
    },
    "/AGIEval/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/AGIEval.zip",
        "md5": "8ceb494a0e3066b8156711377906378a",
    },
    "/lcb_pro": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/lcb_pro.zip",
        "md5": "ff4572e292fe27cabce3ab3b407361bd",
    },
    "/lambada/": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/lambada.zip",
        "md5": "d001d2125743c8aa4d770d4dd1718f29",
    },
    "/mol-instructions": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/mol-instructions.zip",
        "md5": "ea3db4a199222835036235b18306065a",
    },
    "/biology-instruction": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/biology-instruction-fixed.zip",
        "md5": "5e9bc19f403372bed50c7c46afed8291",
    },
    "/climaqa_gold": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/climaqa_gold.zip",
        "md5": "310cd0dc96db2bbbce798c40e2163ac2",
    },
    "/climaqa_silver": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/climaqa_silver.zip",
        "md5": "acdd955f1c170539c5233c12f7227c58",
    },
    "/PHYSICS-textonly": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/PHYSICS-textonly.zip",
        "md5": "92be6846a22dd4da942ca43f0638c709",
    },
    "/OlympiadBench": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/OlympiadBench.zip",
        "md5": "97e8b1ae7f6170d94817288a8930ef00",
    },
    "/longbenchv2": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/longbenchv2.zip",
        "md5": "09b7e06e6f98c5cca8ad597b3d7b42f0",
    },
    "/livestembench": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/livestembench.zip",
        "md5": "0ff59d031c3dcff56a2e00e8c1489f5d",
    },
    "/musr": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/musr.zip",
        "md5": "7447d2a5bec4586035196102135e2af9",
    },
    "/mmlu/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/mmlu.zip",
        "md5": "761310671509a239e41c4b717f7fab9c",
    },
    "/mmmlu_lite": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/mmmlu_lite.zip",
        "md5": "a776af1220e1826fd0608eda1bc4425e",
    },
    "/simpleqa": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/simpleqa.zip",
        "md5": "82af3e1378031c249cd169ed10cc2e91",
    },
    "/svamp/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/svamp.zip",
        "md5": "2be740eadca6123d6bb686c9e6e00ef6",
    },
    "/chinese_simpleqa": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/chinese_simpleqa_fixed_20260630.zip",
        "md5": "e6f17debc27bff4d713a6a9b301134fd",
    },
    "/gpqa/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/gpqa.zip",
        "md5": "2e9657959030a765916f1f2aca29140d",
    },
    "/piqa": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/piqa.zip",
        "md5": "39374924aec45f2f7efdffb1977ce2ba",
    },
    "/CHARM/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/CHARM.zip",
        "md5": "fdf51e955d1b8e0bb35bc1997eaf37cb",
    },
    "/ifeval/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/ifeval.zip",
        "md5": "64d98b6f36b42e7390c9cef76cace75f",
    },
    "/mbpp_plus/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/mbpp_plus.zip",
        "md5": "a1a2207e449462849024660b29e67dde",
    },
    "/mbpp_cn/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/mbpp_cn.zip",
        "md5": "7f449cf86c2e1593a3e6bff700a98bad",
    },
    "/mbpp/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/mbpp.zip",
        "md5": "777739c90f04bce44096a5bc96c8f9e5",
    },
    "/cmmlu/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/cmmlu.zip",
        "md5": "a59f4003d6918509a719ce3bc2a5d5bc",
    },
    "/ceval/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/ceval.zip",
        "md5": "3889202085aebd28b596b98bee43e1aa",
    },
    "/math/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/math.zip",
        "md5": "cb5b4c8378085929e20345174e731fdf",
    },
    "/hellaswag/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/hellaswag.zip",
        "md5": "2b700a02ffb58571c7df8d8d0619256f",
    },
    "/BBH/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/BBH.zip",
        "md5": "60c49f9bef5148aa7e1941328e96a554",
    },
    "/compass_arena/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/compass_arena.zip",
        "md5": "cd59b54a179d16f2a858b359b60588f6",
    },
    "/TheoremQA/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/TheoremQA.zip",
        "md5": "f2793b07bc26510d507aa710d9bd8622",
    },
    "/mathbench_v1/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/mathbench_v1.zip",
        "md5": "50257a910ca43d1f61a610a79fdb16b5",
    },
    "/gsm8k/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/gsm8k.zip",
        "md5": "901e5dc93a2889789a469da9850cdca8",
    },
    "/gsm-hard/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/gsm-hard.zip",
        "md5": "5feff99c4087d34313e226da0358f08a",
    },
    "/mgsm/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/mgsm.zip",
        "md5": "fd7029c19604b944ef891dd1c411e60a",
    },
    "/LCBench2023/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/LCBench2023.zip",
        "md5": "e1a38c94a42ad1809e9e0650476a9306",
    },
    "/humaneval/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/humaneval.zip",
        "md5": "88b1b89dc47b7121c81da6bcd85a69c3",
    },
    "/humanevalx": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/humanevalx.zip",
        "md5": "22930355c03fb73fb5bae14b50f1deb9",
    },
    "/ds1000_data": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/ds1000_data.zip",
        "md5": "1a4990aec04a2fd73ccfad12e2d43b43",
    },
    "/drop_simple_eval/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/drop_simple_eval.zip",
        "md5": "c912afe5b4a63509851cf16e6b91830e",
    },
    "subjective/alignment_bench/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/alignment_bench.zip",
        "md5": "d8ae9a0398526479dbbcdb80fafabceb",
    },
    "subjective/alpaca_eval": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/alpaca_eval.zip",
        "md5": "d7399d63cb46c82f089447160ef49b6a",
    },
    "subjective/arena_hard": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/arena_hard.zip",
        "md5": "02cd09a482cb0f0cd9d2c2afe7a1697f",
    },
    "subjective/mtbench": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/mtbench.zip",
        "md5": "d1afc0787aeac7f1f24872742e161069",
    },
    "subjective/fofo": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/fofo.zip",
        "md5": "8a302712e425e27e4292a9369df5b9d3",
    },
    "subjective/followbench": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/followbench.zip",
        "md5": "da7a831817c969da15d1e78d4a245d8a",
    },
    "subjective/mtbench101": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/mtbench101.zip",
        "md5": "5d80257bc9929ebe5cfbf6d11184b04c",
    },
    "subjective/WildBench": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/wildbench.zip",
        "md5": "b06252857f1f8f44a17b1bfca4888ff4",
    },
    "/ruler/": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/ruler.zip",
        "md5": "c60bdfff3d02358067104cc1dea7c0f7",
    },
    "/scicode": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/scicode.zip",
        "md5": "9c6c64b8c70edc418f713419ea39989c",
    },
    "/commonsenseqa": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/commonsenseqa.zip",
        "md5": "c4a82fc07c81ae1462605f5d7fd2bb2e",
    },
    "FewCLUE": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/FewCLUE.zip",
        "md5": "7976e2bb0e9d885ffd3c55f7c5d4021e",
    },
    "/race": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/race.zip",
        "md5": "b758251764a264746cf45749c02363f9",
    },
    "/ARC": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/ARC.zip",
        "md5": "d720629b69f1a51cfe78bf65b00b44f6",
    },
    "/SuperGLUE": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/SuperGLUE.zip",
        "md5": "b60904915b0b61d1a04ea52280169936",
    },
    "SQuAD2.0": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/SQuAD2.0.zip",
        "md5": "1321cbf9349e1102a57d31d1b2bfdd7e",
    },
    "/Matbench":{
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/Matbench.zip",
        "md5": "99f9457f54f4f419da9556af56ac4c24",
    },
    "mmlu_pro": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/mmlu_pro.zip",
        "md5": "e3200c7380f4cea5f13c768f2815fabb",
    },
    "multipl_e": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/multipl_e.zip",
        "md5": "24462aac7a38a4a62f5c5e89eb614e20",
    },
    "/Longbench": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/Longbench.zip",
        "md5": "ab0cb9e520ae5cfb899bf38b564249bb",
    },
    "/needlebench": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/needlebench.zip",
        "md5": "dad5c903ebfea16eaf186b8997aeedad",
    },
    "/teval": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/teval.zip",
        "md5": "7628ab5891a26bf96ca17becfd044867",
    },
    "/code_generation_lite": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/code_generation_lite.zip",
        "md5": "d301829ca76ec42edabfe31581388da6",
    },
    "/execution-v2": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/execution-v2.zip",
        "md5": "019ef1a0686ee6ca34f51c8af104fcd9",
    },
    "/test_generation": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/test_generation.zip",
        "md5": "918a6ea2b1eee6f2b1314db3c21cb4c7",
    },
    "/aime.jsonl": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/aime.zip",
        "md5": "fbe2d0577fc210962a549f8cea1a00c8",
    },
    "/aime2025": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/aime2025.zip",
        "md5": "aa18cd5d2e2de246c5397f5eb1e61004",
    },
    "/aime2026": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/aime2026.zip",
        "md5": "4230d87b80646c811ada0e4bb2efe3a3",
    },
    "/hmmt2026": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/hmmt_feb_2026.zip",
        "md5": "442642baa94de9e8a67903d7d5aef44b",
    },
    "/arxivmath/": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/arxivmath.zip",
        "md5": "aef73bc47b01812158fb3d36ce13d067",
    },
    "/hardmtbench/": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/hardmtbench.zip",
        "md5": "41b911a33865a2a63dbe1ed3e79907da",
    },
    "/rebuttalbench/": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/rebuttalbench.zip",
        "md5": "f8272c40a5f49d92611c8fe54ed52c4a",
    },
    "/fatex/": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/fatex.zip",
        "md5": "66d2b3751baad47ba681ff311ae6b3f7",
    },
    "/fateh/": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/fateh.zip",
        "md5": "235fd122bb609f84711239af3e2c595d",
    },
    "/sumsurvey/": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/sumsurvey.zip",
        "md5": "f4f07eb68369c695c32571fbad0b4c25",
    },
    "/cmo": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/cmo.zip",
        "md5": "fad52c81290506a8ca74f46b5400d8fc",
    },
    "/nq-open": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/nq-open.zip",
        "md5": "a340521e5c9ec591227dcb367f718b25",
    },
    "/winogrande": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/winogrande.zip",
        "md5": "9e949a75eacc26ed4fd2b9aa870b495b",
    },
    "/triviaqa": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/triviaqa.zip",
        "md5": "e6a118d744236814926b2ec7ec66c034",
    },
    "/GAOKAO-BENCH": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/GAOKAO-BENCH.zip",
        "md5": "ba3c71b8b9db96d2a0664b977c4f9784",
    },
    "/WikiBench": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/WikiBench.zip",
        "md5": "6dac1d1a3133fe1effff185cbf71d928",
    },
    "/babilong": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/babilong.zip",
        "md5": "e400864c31bc58d29eaa3e199751f99b",
    },
    "/korbench": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/korbench.zip",
        "md5": "9107597d137e7362eaf7d218ddef7a6d",
    },
    "/bbeh": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/bbeh.zip",
        "md5": "43a3c2d73aee731ac68ac790bc9a358e",
    },
    "subjective/judgerbench": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/judgerbench.zip",
        "md5": "60d605883aa8cac9755819140ab42c6b"
    },
    "/arc_prize_public_evaluation": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/arc_prize_public_evaluation.zip",
        "md5": "367a33977651496efddba7670009807e"
    },
    "P-MMEval": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/pmmeval.zip",
        "md5": "09e401e6229a50647b9e13c429e634d1",
    },
    "LiveMathBench": {
        'url':
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/LiveMathBench.zip",
        "md5": "d0781f9185c9bb50e81e6e3ca8c59013",
    },
    "bigcodebench": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/bigcodebench.zip",
        "md5": "270f399f4142b74f47ecff116cc3b21d"
    },
    "ChemBench4K": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/ChemBench4K.zip",
        "md5": "fc23fd21b2566a5dbbebfa4601d7779c"
    },
    "SRBENCH": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/srbench.zip",
        "md5": "384537d681dceb1c76ba52e4004c5714"
    },
    
    "nejmaibench": {
        "url":
        "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/nejmaibench.zip",
        "md5": "e6082cae3596b3ebea73e23ba445b99e"
    },
    "humaneval_pro": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/humaneval_pro.zip",
        "md5": "4c6fe556e84e905e4f0902d699e46de5",
    },
    "mbpp_pro": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/mbpp_pro.zip",
        "md5": "eac330b8a0a8687f006265c9383503ce",
    },
    "medbullets": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/medbullets.zip",
        "md5": "b63130999c1f28d57acba1c7852639f8",
    },
    "/phybench": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/phybench.zip",
        "md5": "a4209b820f6384f69ec88fa816db9e4b",
    },
    "/SciReasoner": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/SciReasoner.zip",
        "md5": "2cf692234badc836fb80c4cf756d5160",
    },
    "/imo-bench-answerbench": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/imo-bench-answerbench.zip",
        "md5": "34b814c97344016d5b597d75a8fff7be",
    },
    "/GrandPhysics": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/GrandPhysics_50_questions.zip",
        "md5": "06e37ec7676c800d3c0010ee4cb93765",
    },
    "/weddoo_bench": {
        "url": "http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/weddoo_bench.zip",
        "md5": "31885c7e63748429a12d6c585cff3ca4",
    }
}
