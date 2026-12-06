# -*- coding: utf-8 -*-
"""
Базовый BERTopic по репликам информанта из DOCX-транскриптов.

Скрипт извлекает реплики с маркером «И:», рассчитывает эмбеддинги по оригинальному
тексту до лемматизации, очищает и лемматизирует корпус (сохраняя отрицание «не»),
обучает базовую модель BERTopic с заданным фиксированным диапазоном n-грамм,
оценивает качество кластеризации (Silhouette score, Topic diversity) и сохраняет
тексты с эмбеддингами для следующего этапа — guided_topic_modeling.py.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import json
import random
import re
from functools import lru_cache
from pathlib import Path
import shutil
import nltk
import numpy as np
import pandas as pd
import pymorphy3
import torch
from bertopic import BERTopic
from docx import Document
from hdbscan import HDBSCAN
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score
from umap import UMAP


SEED = 42
DATA_DIR = None          # Папка с DOCX-файлами, если None, проверяются ./data, текущая папка и /content
FILE_PATTERN = "*.docx"  # Маска поиска транскриптов внутри выбранной папки
MIN_UTTERANCE_LEN = 12   # Минимальная длина реплики информанта в символах

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
NGRAM_RANGE = (2, 3)     # Фиксированный диапазон n-грамм для описания тем
MIN_DF = 2
TOP_N = 15
N_NEIGHBORS = 16
MIN_CLUSTER_SIZE = 10
MIN_SAMPLES = 2


CUSTOM_STOP_LEMMAS = set()

POST_FILTER = set()


def set_deterministic_seed(seed: int = 42) -> None:
    """Фиксирует генераторы случайных чисел Python, NumPy и PyTorch для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


nltk.download("stopwords", quiet=True)
morph = pymorphy3.MorphAnalyzer()
STOP_WORDS = (set(stopwords.words("russian")) | CUSTOM_STOP_LEMMAS) - {"не"}


@lru_cache(maxsize=50_000)
def get_lemma(token: str) -> str:
    """Возвращает нормальную форму слова через pymorphy3 с кэшированием частых словоформ."""
    return morph.parse(token)[0].normal_form


def find_transcript_files(data_dir: str | None, pattern: str) -> list[str]:
    """
    Ищет DOCX-файлы в указанной папке либо последовательно в ./data, текущей директории
    и /content (для совместимости как с локальным запуском из репозитория, так и с Google Colab).
    """
    search_dirs = [Path(data_dir)] if data_dir else [Path("data"), Path("."), Path("/content")]
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        matched = sorted(
            str(p) for p in directory.glob(pattern)
            if p.is_file() and not p.name.startswith("~$")
        )
        if matched:
            return matched
    return []


def extract_informant_utterances(filepath: str, min_len: int) -> list[str]:
    """
    Извлекает из абзацев и таблиц DOCX-документа реплики информанта с префиксом «И:»
    длиной не менее min_len символов.
    """
    doc = Document(filepath)
    lines = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                lines.extend(p.text for p in cell.paragraphs)

    utterances = []
    for line in lines:
        line = line.strip()
        if re.match(r"^И\s*:", line, flags=re.IGNORECASE):
            text = re.sub(r"^И\s*:\s*", "", line, flags=re.IGNORECASE).strip()
            if len(text) >= min_len:
                utterances.append(text)
    return utterances


def lemmatize_text(text: str, stop_words: set[str]) -> str:
    """
    Приводит кириллические токены к нормальной форме и фильтрует стоп-слова,
    сохраняя частицу «не» для учёта отрицаний в составных n-граммах.
    """
    tokens = re.findall(r"[а-яё]+", text.lower())
    lemmas = []
    for token in tokens:
        if len(token) < 2:
            continue
        lemma = get_lemma(token)
        if lemma == "не" or lemma not in stop_words:
            lemmas.append(lemma)
    return " ".join(lemmas)


def filter_topic_keywords(
    topic_model: BERTopic,
    topic_ids: list[int],
    post_filter: set[str],
    top_n: int
) -> dict[int, list[tuple[str, float]]]:
    """Отбирает до top_n ключевых n-грамм для каждой темы с учётом постфильтра."""
    keywords = {}
    for tid in topic_ids:
        raw_words = topic_model.get_topic(tid) or []
        cleaned = [
            (str(w), float(score))
            for w, score in raw_words
            if len(w) > 1 and w not in post_filter and not w.startswith("не не")
        ]
        keywords[tid] = cleaned[:top_n]
    return keywords


def compute_clustering_metrics(
    embeddings: np.ndarray,
    topics: np.ndarray,
    topic_keywords: dict[int, list[tuple[str, float]]]
) -> dict[str, float | int | None]:
    """
    Рассчитывает долю шума, косинусный коэффициент силуэта по нешумовым репликам
    и Topic diversity (долю уникальных n-грамм среди топ-слов всех выделенных тем).
    """
    n_docs = len(topics)
    n_outliers = int(np.sum(topics == -1))
    mask = topics != -1
    topic_ids = sorted(set(topics[mask]))

    silhouette = None
    if len(topic_ids) >= 2 and int(np.sum(mask)) > len(topic_ids):
        try:
            silhouette = float(silhouette_score(embeddings[mask], topics[mask], metric="cosine"))
        except ValueError:
            silhouette = None

    all_terms = [w for tid in topic_ids for w, _ in topic_keywords.get(tid, [])]
    diversity = (len(set(all_terms)) / len(all_terms)) if all_terms else None

    return {
        "n_docs": n_docs,
        "n_topics": len(topic_ids),
        "n_outliers": n_outliers,
        "outlier_ratio_pct": round(n_outliers / n_docs * 100, 2) if n_docs else 0.0,
        "silhouette_cosine": silhouette,
        "topic_diversity": diversity,
    }


def save_bertopic_model(model: BERTopic, path: str, embedding_model_name: str) -> None:
    """
    Сохраняет модель в формате safetensors, временно добавляя поддержку
    numpy-типов в стандартный JSON-сериализатор. При сбое сохранение в .pkl.
    """
    target = Path(path)

    orig_default = json.JSONEncoder.default

    def _numpy_json_default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return orig_default(self, obj)

    json.JSONEncoder.default = _numpy_json_default
    try:
        model.save(
            str(target),
            serialization="safetensors",
            save_ctfidf=True,
            save_embedding_model=embedding_model_name,
        )
        print(f"Модель успешно сохранена в папку {target} (формат safetensors).")
    except Exception as exc:
        if target.is_dir():
            shutil.rmtree(target)
        fallback_path = f"{path}.pkl"
        print(f"Сохранение в safetensors не удалось ({exc}). Сохраняем в {fallback_path}.")
        model.save(fallback_path, serialization="pickle")
    finally:
        json.JSONEncoder.default = orig_default

def main() -> None:
    set_deterministic_seed(SEED)

    transcript_files = find_transcript_files(DATA_DIR, FILE_PATTERN)
    if not transcript_files:
        raise FileNotFoundError(
            "DOCX-файлы не найдены. Поместите транскрипты в папку ./data, текущую директорию "
        )

    all_utterances, doc_sources = [], []
    for filepath in transcript_files:
        try:
            utterances = extract_informant_utterances(filepath, MIN_UTTERANCE_LEN)
        except Exception as exc:
            print(f"Не удалось прочитать {os.path.basename(filepath)}: {exc}")
            continue
        all_utterances.extend(utterances)
        doc_sources.extend([os.path.basename(filepath)] * len(utterances))
        print(f"{os.path.basename(filepath)}: {len(utterances)} реплик")

    if len(all_utterances) < 15 or len(all_utterances) <= N_NEIGHBORS:
        raise ValueError(
            f"Недостаточно реплик для анализа ({len(all_utterances)}). "
            f"Требуется минимум 15 и строго больше N_NEIGHBORS ({N_NEIGHBORS})."
        )

    print(f"Всего извлечено реплик информанта: {len(all_utterances)}")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    embeddings = embedding_model.encode(
        all_utterances,
        show_progress_bar=True,
        batch_size=32,
        convert_to_numpy=True
    )

    processed = [lemmatize_text(text, STOP_WORDS) for text in all_utterances]
    valid_indices = [i for i, text in enumerate(processed) if text.strip()]

    if len(valid_indices) < 15 or len(valid_indices) <= N_NEIGHBORS:
        raise ValueError(
            f"После лемматизации осталось слишком мало непустых реплик ({len(valid_indices)}). "
            "Проверьте список стоп-слов или уменьшите N_NEIGHBORS."
        )

    valid_orig = [all_utterances[i] for i in valid_indices]
    valid_docs = [processed[i] for i in valid_indices]
    valid_sources = [doc_sources[i] for i in valid_indices]
    embeddings = embeddings[valid_indices]
    print(f"Непустых реплик после лемматизации: {len(valid_docs)}")

    vectorizer = CountVectorizer(
        ngram_range=NGRAM_RANGE,
        min_df=MIN_DF,
        max_features=2000,
        token_pattern=r"(?u)\b\w+\b"
    )
    umap_model = UMAP(
        n_neighbors=N_NEIGHBORS,
        n_components=5,
        min_dist=0.1,
        metric="cosine",
        random_state=SEED,
        unique=True
    )
    hdbscan_model = HDBSCAN(
        min_cluster_size=MIN_CLUSTER_SIZE,
        min_samples=MIN_SAMPLES,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True
    )

    topic_model = BERTopic(
        language="multilingual",
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        top_n_words=max(30, TOP_N * 2),
        embedding_model=None,
        calculate_probabilities=False,
        verbose=True
    )

    topics, _ = topic_model.fit_transform(valid_docs, embeddings=embeddings)
    topics = np.asarray(topics, dtype=int)
    topic_ids = sorted(set(topics[topics != -1]))

    topic_keywords = filter_topic_keywords(topic_model, topic_ids, POST_FILTER, TOP_N)
    metrics = compute_clustering_metrics(embeddings, topics, topic_keywords)

    topic_names = {-1: "Шум / Без темы"}
    topic_rows = []
    for tid in topic_ids:
        words = [w for w, _ in topic_keywords[tid]]
        name = " | ".join(words[:8]) if words else f"Тема {tid}"
        topic_names[tid] = name
        topic_rows.append({
            "ID темы": int(tid),
            "Количество реплик": int(np.sum(topics == tid)),
            "Ключевые слова": " | ".join(words),
            "Название темы": name
        })

    df_topics = pd.DataFrame(topic_rows)
    df_results = pd.DataFrame({
        "file": valid_sources,
        "original": valid_orig,
        "processed": valid_docs,
        "topic": topics,
        "topic_name": [topic_names.get(int(t), "Шум / Без темы") for t in topics]
    })
    df_metrics = pd.DataFrame([metrics])

    print(f"Реплик в анализе:  {metrics['n_docs']}")
    print(f"Выделено тем:      {metrics['n_topics']}")
    print(f"Шумовых реплик:    {metrics['n_outliers']} ({metrics['outlier_ratio_pct']:.1f}%)")
    sil_str = f"{metrics['silhouette_cosine']:.3f}" if metrics["silhouette_cosine"] is not None else "н/д"
    div_str = f"{metrics['topic_diversity']:.3f}" if metrics["topic_diversity"] is not None else "н/д"
    print(f"Silhouette (cos):  {sil_str}")
    print(f"Topic diversity:   {div_str}\n")

    if not df_topics.empty:
        print(df_topics.to_string(index=False))
    else:
        print("[Предупреждение] Все реплики попали в шум (-1). Попробуйте уменьшить MIN_CLUSTER_SIZE.")

    df_results.to_csv("bertopic_results.csv", index=False, encoding="utf-8-sig")
    df_topics.to_csv("bertopic_topics.csv", index=False, encoding="utf-8-sig")
    df_metrics.to_csv("bertopic_metrics.csv", index=False, encoding="utf-8-sig")
    np.save("bertopic_embeddings.npy", embeddings)
    save_bertopic_model(topic_model, "bertopic_model", EMBEDDING_MODEL_NAME)

    print("Готово. Сохранены все файлы для второго этапа.")


if __name__ == "__main__":
    main()

