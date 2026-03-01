import os
import shutil
import json
from pathlib import Path
import re

def classify_dataset(dataset):
    """
    Classify whether the given dataset belongs to the MLE (Machine Learning Essentials) category.

    Args:
        dataset (str): The name of the dataset (e.g., "denoising-dirty-documents").

    Returns:
        Tuple[str, str]: Returns ("MLE", competition_id) if it is classified as MLE;
                         otherwise, returns (original dataset name, competition_id).
    """
    dataset = dataset.replace('_', '-')  # Normalize dataset name
    competition_id = dataset

    # 原始 MLE 数据集集合
    mle_datasets = {
        "aptos2019-blindness-detection",
        "google-quest-challenge",
        "aerial-cactus-identification",
        "stanford-covid-vaccine",
        "petfinder-pawpularity-score",
        "denoising-dirty-documents",
        "detecting-insults-in-social-commentary",
        "jigsaw-toxic-comment-classification-challenge",
        "leaf-classification",
        "mlsp-2013-birds",
        "nomad2018-predict-transparent-conductors",
        "random-acts-of-pizza",
        "tabular-playground-series-may-2022",
        "text-normalization-challenge-english-language",
        "spooky-author-identification",
        "ventilator-pressure-prediction"
    }

    # 补充 `.cache/mle-bench/data` 中的所有数据集
    cache_data = [
        "aptos2019-blindness-detection",
        "denoising-dirty-documents",
        "google-quest-challenge",
        "lmsys-chatbot-arena",
        "mlsp-2013-birds",
        "new-york-city-taxi-fare-prediction",
        "petfinder-pawpularity-score",
        "predict-volcanic-eruptions-ingv-oe",
        "random-acts-of-pizza",
        "spooky-author-identification",
        "stanford-covid-vaccine",
        "statoil-iceberg-classifier-challenge",
        "tensorflow-speech-recognition-challenge",
        "tgs-salt-identification-challenge",
        "us-patent-phrase-to-phrase-matching",
        "ventilator-pressure-prediction"
    ]

    mle_bench_lite=[
    "aerial-cactus-identification",
    "aptos2019-blindness-detection",
    "denoising-dirty-documents",
    "detecting-insults-in-social-commentary",
    "dog-breed-identification",
    "dogs-vs-cats-redux-kernels-edition",
    "histopathologic-cancer-detection",
    "jigsaw-toxic-comment-classification-challenge",
    "leaf-classification",
    "mlsp-2013-birds",
    "new-york-city-taxi-fare-prediction",
    "nomad2018-predict-transparent-conductors",
    "plant-pathology-2020-fgvc7",
    "random-acts-of-pizza",
    "ranzcr-clip-catheter-line-classification",
    "siim-isic-melanoma-classification",
    "spooky-author-identification",
    "tabular-playground-series-dec-2021",
    "tabular-playground-series-may-2022",
    "text-normalization-challenge-english-language",
    "text-normalization-challenge-russian-language",
    "the-icml-2013-whale-challenge-right-whale-redux", # mark
    ]

    mle_bench_medium = [
    "AI4Code",
    "alaska2-image-steganalysis",
    "billion-word-imputation",
    "casava-leaf-disease-classification",
    "cdicount-image-classification-challenge",
    "chaii-hindi-and-tamil-question-answering",
    "champs-scalar-coupling",
    "facebook-recruiting-iii-keyword-extraction",
    "freesound-audio-tagging-2019",
    "google-quest-challenge",
    "h-and-m-personalized-fashion-recommendations",
    "herbarium-2020-fgvc7",
    "herbarium-2021-fgvc8",
    "herbarium-2022-fgvc9",
    "hotel-id-2021-fgvc8",
    "hubmap-kidney-segmentation",
    "icecube-neutrinos-in-deep-ice",
    "imet-2020-fgvc7",
    "inaturalist-2019-fgvc6",
    "iwildcam-2020-fgvc7",
    "jigsaw-unintended-bias-in-toxicity-classification",
    "kuzushiji-recognition",
    "learning-agency-lab-automated-essay-scoring-2",
    "lmsys-chatbot-arena",
    "multi-modal-gesture-recognition",
    "osic-pulmonary-fibrosis-progression",
    "petfinder-pawpularity-score",
    "plant-pathology-2021-fgvc8",
    "seti-breakthrough-listen",
    "statoil-iceberg-classifier-challenge",
    "tensorflow-speech-recognition-challenge",
    "tensorflow2-question-answering",
    "tgs-salt-identification-challenge",
    "tweet-sentiment-extraction",
    "us-patent-phrase-to-phrase-matching",
    "uw-madison-gi-tract-image-segmentation",
    "ventilator-pressure-prediction",
    "whale-categorization-playground",
    ]


    mle_bench_high = [
        "3d-object-detection-for-autonomous-vehicles",
        "bms-molecular-translation",
        "google-research-identify-contrails-reduce-global-warming",
        "hms-harmful-brain-activity-classification",
        "iwildcam-2019-fgvc6",
        "nfl-player-contact-detection",
        "predict-volcanic-eruptions-ignoy-oe",
        "rsna-2022-cervical-spine-fracture-detection",
        "rsna-breast-cancer-detection",
        "rsna-miccai-brain-tumor-radiogenomic-classification",
        "siim-covid19-detection",
        "smartphone-decimeter-2022",
        "stanford-covid-vaccine",
        "vesuvius-challenge-ink-detection",
        "vinbigdata-chest-xray-abnormalities-detection",
    ]

    # 合并去重
    mle_datasets.update(cache_data)
    mle_datasets.update(mle_bench_lite)
    mle_datasets.update(mle_bench_medium)
    mle_datasets.update(mle_bench_high)
    if dataset in mle_datasets:
        return "MLE", competition_id
    else:
        return dataset, competition_id



def update_imports_in_file(file_path: str, old_module: str, new_module: str):
    """
    更新单个Python文件中的import语句
    
    Args:
        file_path: Python文件路径
        old_module: 旧的模块名 (如 'MLE')
        new_module: 新的模块名 (如 'aerial_cactus_identification')
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 替换import语句中的模块名
        # 处理 import workspace.MLE.workflows... 格式
        pattern1 = rf'import\s+workspace\.{old_module}\.workflows'
        replacement1 = f'import workspace.{new_module}.workflows'
        content = re.sub(pattern1, replacement1, content)
        
        # 处理 from workspace.MLE.workflows... import ... 格式
        pattern2 = rf'from\s+workspace\.{old_module}\.workflows'
        replacement2 = f'from workspace.{new_module}.workflows'
        content = re.sub(pattern2, replacement2, content)
        
        # 写回文件
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
            
        return True
    except Exception as e:
        print(f"Error updating {file_path}: {e}")
        return False

def update_all_imports(directory: str, old_module: str, new_module: str):
    """
    递归更新目录中所有Python文件的import语句
    
    Args:
        directory: 要处理的目录路径
        old_module: 旧的模块名
        new_module: 新的模块名
    """
    updated_files = []
    
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.py'):
                file_path = os.path.join(root, file)
                if update_imports_in_file(file_path, old_module, new_module):
                    updated_files.append(file_path)
                    print(f"Updated imports in: {file_path}")
    
    return updated_files

def setup_ml_workflow_directories(dataset: str, optimized_path: str, initial_round_path: str):
    """
    清空优化路径下的workflows目录，并从初始轮次路径复制内容
    将dataset中的横线替换为下划线以避免import问题，并更新所有import语句
    """
    # 将横线替换为下划线
    dataset_normalized = dataset.replace('-', '_')
    
    optimized_workflows_path = os.path.join(optimized_path, dataset_normalized, "workflows")
    initial_workflows_path = os.path.join(initial_round_path, "DSflow", "workflows")

    # print(optimized_workflows_path, initial_workflows_path)

    if os.path.exists(optimized_workflows_path):
        shutil.rmtree(optimized_workflows_path)
        print(f"Removed: {optimized_workflows_path}")
    
    os.makedirs(os.path.dirname(optimized_workflows_path), exist_ok=True)

    if os.path.exists(initial_workflows_path):
        # 复制文件
        shutil.copytree(initial_workflows_path, optimized_workflows_path)
        print(f"Copied from {initial_workflows_path} to {optimized_workflows_path}")
        
        # 更新所有Python文件中的import语句
        print(f"\nUpdating imports from 'DSflow' to '{dataset_normalized}'...")
        updated_files = update_all_imports(optimized_workflows_path, "DSflow", dataset_normalized)
        print(f"Successfully updated {len(updated_files)} files")
    else:
        print(f"Warning: Source path does not exist: {initial_workflows_path}")



def create_competition_file(file_path: str, competition_id: str) -> str:
    """
    创建一个新的竞赛数据文件，将原文件路径中的'mle'替换为competition_id，
    并写入competition_id信息。
    
    Args:
        file_path (str): 原始文件路径，例如 "data/datasets/mle_validate.jsonl"
        competition_id (str): 竞赛ID，用于替换'mle'
    
    Returns:
        str: 新创建的文件路径
    """
    # 替换文件路径中的 'mle' 为 competition_id
    new_file_path = file_path.replace('mle', competition_id)
    
    # 确保目录存在
    directory = os.path.dirname(new_file_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    
    # 创建文件并写入数据
    with open(new_file_path, 'w', encoding='utf-8') as f:
        data = {"competition_id": competition_id}
        f.write(json.dumps(data) + '\n')
    
    return new_file_path

# 使用示例
# new_path = create_competition_file("data/datasets/mle_validate.jsonl", "aerial-cactus-identification")
# 将创建文件: data/datasets/aerial-cactus-identification_validate.jsonl