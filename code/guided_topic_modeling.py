# -*- coding: utf-8 -*-
"""
Guided BERTopic, расчёт метрик качества и построение сетевых графов.

Запускается после выполнения topic_modeling_bigrams.py и использует сохранённые
оригинальные реплики, лемматизированный корпус (bertopic_results.csv) и матрицу
эмбеддингов (bertopic_embeddings.npy) без повторного кодирования корпуса.
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import random
import re
import shutil
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import pymorphy3
import torch
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score
from umap import UMAP


SEED = 42
RESULTS_CSV = "bertopic_results.csv"
EMBEDDINGS_NPY = "bertopic_embeddings.npy"
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

NGRAM_RANGE = (2, 3)     # Фиксированный диапазон n-грамм для описания тем и обоих графов
MIN_DF = 2
TOP_N = 15
N_NEIGHBORS = 16
MIN_CLUSTER_SIZE = 10
MIN_SAMPLES = 2
PERCENTILE = 95          # Перцентиль отсечения слабых связей на графе ко-встречаемости


# Слова и словосочетания в seed-темах можно задавать в любой форме:
# normalize_seed_topics() автоматически приведёт их к леммам корпуса.
RAW_SEED_TOPICS = [
    ["ради интерес", "пользоваться приложение", "взвешиваться месяц",
     "набрать вес", "не набирать", "вес", "интерес", "чувствовать вес",
     "вес стабильно", "весы", "килограмм", "потерять", "сбросить",
     "взвешиваться", "набрать", "стабильно", "ежедневно", "утром", "контроль"],
    ["мерить давление", "вести дневник", "голова болеть", "давление высокий",
     "не пользоваться", "давление", "пульс", "тонометр", "лекарство",
     "померить", "таблетка", "высокий", "мерить"],
    ["доверять врач", "врач не ходить", "особо доверять", "принцип тема",
     "большой доверять", "обратить внимание", "не доверять",
     "не особо доверять", "доверять", "врач", "специалист",
     "рекомендация", "назначить", "доктор", "сходить", "доверие"],
    ["доверять", "внимание", "блогер", "доверять интернет",
     "не смотреть информация", "несколько источник", "информация читать",
     "интернет", "информация", "источник", "научный", "медицина",
     "почитать", "новость", "телевизор", "инстаграм", "попадаться"],
    ["заниматься спорт", "спорт заниматься", "профессиональный спорт",
     "ходить зал", "не заниматься", "не любить", "не полезный",
     "заниматься дом", "дом заниматься", "спорт", "заниматься",
     "ходить", "бегать", "активность", "тренировка", "фитнес",
     "нагрузка", "зал"],
    ["отслеживать шаг", "смотреть сон", "смотреть часы", "пользоваться год",
     "день смотреть", "часы появиться", "не пользоваться", "не носить",
     "шагомер", "отслеживать сон", "шагомер пользоваться", "фаза сна",
     "трекер", "отслеживать шаги", "часы", "браслет", "фитнес браслет",
     "сон", "пульс", "спать", "час", "отслеживать", "телефон",
     "приложение", "посмотреть", "находить", "рука", "тысяча", "шаг",
     "количество", "календарь", "километр", "прогулка", "гулять"],
    ["количество шаг", "часть здоровье", "посмотреть пройти", "шаг сделать",
     "интересно посмотреть", "обращать внимание", "не обращать внимание",
     "не обращать", "не отслеживать", "внимание", "шаг", "посмотреть",
     "интересно", "особо", "правило", "бывало", "замечать", "следить",
     "контроль"],
    ["радоваться", "испытывать радость", "испытывать тревога",
     "чувство вина", "чувство гордость", "панический атака",
     "обрадоваться", "обрадовать", "радость", "расстроиться", "эмоции",
     "безразличие", "беспокойство", "тревога", "любопытство",
     "удивление", "удивлять", "эмоция", "чувствовать", "вина",
     "сожаление"],
    ["питание", "считать бжу", "следить калория", "правильный питание",
     "здоровый питание", "ограничение питание", "калория", "еда",
     "питаться", "жирный", "продукт", "готовить", "здоровый", "следить",
     "стараться", "взвешивать", "диета", "режим", "белки", "жиры",
     "углеводы"],
    ["не соглашаться", "не согласиться", "записать врач", "записывать муж",
     "не слушать", "заставлять", "ответственность", "конфликт",
     "советовать сходить", "заставлять вести", "не заставлять", "муж",
     "жена", "мнение", "лень", "прислушиваться", "предложить", "спорить",
     "отказывать", "давить", "компромисс"],
    ["первый эмоция", "отслеживать самочувствие", "общий ощущение",
     "ощущение ориентироваться", "ощущение первый", "чувствовать",
     "ощущение", "самочувствие", "хороший", "плохой", "энергия", "тело",
     "симптом", "дискомфорт", "легкость", "усталость", "бодрость"]
]

POST_FILTER: set[str] = set()


def set_deterministic_seed(seed: int = 42) -> None:
    """Фиксирует генераторы случайных чисел Python, NumPy и PyTorch для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


morph = pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=50_000)
def get_lemma(token: str) -> str:
    """Возвращает нормальную форму слова через pymorphy3 с кэшированием частых словоформ."""
    return morph.parse(token)[0].normal_form


def normalize_seed_topics(raw_topics: list[list[str]]) -> list[list[str]]:
    """
    Приводит все слова и словосочетания в списке seed-тем к начальным формам (леммам)
    и убирает дубликаты внутри каждой темы с сохранением порядка, чтобы формулировки
    точно совпадали со словарём лемматизированного корпуса.
    """
    normalized = []
    for topic in raw_topics:
        seen = set()
        clean_phrases = []
        for phrase in topic:
            lemmas = [get_lemma(tok) for tok in re.findall(r"[а-яё]+", phrase.lower())]
            if lemmas:
                norm_phrase = " ".join(lemmas)
                if norm_phrase not in seen:
                    seen.add(norm_phrase)
                    clean_phrases.append(norm_phrase)
        if clean_phrases:
            normalized.append(clean_phrases)
    return normalized


def filter_topic_keywords(
    topic_model: BERTopic,
    topic_ids: list[int],
    post_filter: set[str],
    top_n: int
) -> dict[int, list[tuple[str, float]]]:
    """Отбирает до top_n наиболее весомых n-грамм для каждой темы с учётом постфильтра."""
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
    и Topic diversity (долю уникальных n-грамм среди ключевых выражений всех тем).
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


def build_topic_link_graph(
    topic_keywords: dict[int, list[tuple[str, float]]]
) -> tuple[nx.Graph, dict[str, list[int]]]:
    """Строит граф связей между темами, имеющими общие ключевые n-граммы."""
    word_to_topics = defaultdict(set)
    for tid, items in topic_keywords.items():
        for word, _ in items:
            word_to_topics[word].add(tid)

    shared_words = {w: sorted(tids) for w, tids in word_to_topics.items() if len(tids) >= 2}

    graph = nx.Graph()
    graph.add_nodes_from(topic_keywords.keys())
    for word, tids in shared_words.items():
        for u, v in combinations(tids, 2):
            if graph.has_edge(u, v):
                graph[u][v]["words"].append(word)
                graph[u][v]["weight"] += 1
            else:
                graph.add_edge(u, v, words=[word], weight=1)
    return graph, shared_words


def build_cooccurrence_graph(
    docs: list[str],
    topics: np.ndarray,
    topic_keywords: dict[int, list[tuple[str, float]]],
    post_filter: set[str],
    percentile: int
) -> tuple[nx.Graph, float | None]:
    """
    Строит граф ко-встречаемости ключевых n-грамм внутри реплик каждой темы.
    Узлы кодируются парой (topic_id, ngram), чтобы одинаковые фразы из разных тем
    не сливались между собой; слабые рёбра отсекаются по заданному перцентилю веса.
    """
    co_graph = nx.Graph()
    for tid, items in topic_keywords.items():
        terms = [w for w, _ in items if w not in post_filter]
        docs_for_topic = [docs[i] for i, t in enumerate(topics) if t == tid]
        if not terms or not docs_for_topic:
            continue

        max_n = max(len(t.split()) for t in terms)
        vec = CountVectorizer(
            vocabulary={t: i for i, t in enumerate(terms)},
            binary=True,
            ngram_range=(1, max_n),
            token_pattern=r"(?u)\b\w+\b"
        )
        matrix = vec.transform(docs_for_topic)
        co_matrix = (matrix.T @ matrix).toarray()
        freqs = np.asarray(matrix.sum(axis=0)).ravel()

        for i, term in enumerate(terms):
            co_graph.add_node((tid, term), topic=tid, ngram=term, freq=int(freqs[i]))

        for i, j in combinations(range(len(terms)), 2):
            w = int(co_matrix[i, j])
            if w > 0:
                co_graph.add_edge((tid, terms[i]), (tid, terms[j]), weight=w)

    weights = [d["weight"] for _, _, d in co_graph.edges(data=True)]
    threshold = None
    if weights:
        threshold = float(np.percentile(weights, percentile))
        co_graph.remove_edges_from(
            [(u, v) for u, v, d in co_graph.edges(data=True) if d["weight"] < threshold]
        )

    co_graph.remove_nodes_from([n for n, deg in co_graph.degree() if deg == 0])
    return co_graph, threshold


def save_topic_link_plot(graph: nx.Graph, output_path: str, seed: int = 42) -> None:
    """Отрисовывает и сохраняет в PNG (300 DPI) граф связей тем через общие ключевые слова."""
    fig, ax = plt.subplots(figsize=(14, 9))
    if not graph.number_of_edges():
        ax.text(
            0.5, 0.5, "Нет общих ключевых слов между темами",
            ha="center", va="center", fontsize=14
        )
    else:
        pos = nx.spring_layout(graph, seed=seed, k=1.2)
        nodes = list(graph.nodes())
        nx.draw_networkx_nodes(graph, pos, node_size=1800, node_color="lightcoral", alpha=0.9, ax=ax)
        nx.draw_networkx_labels(
            graph, pos, labels={n: f"Тема {n}" for n in nodes}, font_size=10, font_weight="bold", ax=ax
        )
        nx.draw_networkx_edges(graph, pos, width=2, alpha=0.6, edge_color="gray", ax=ax)
        edge_labels = {(u, v): ", ".join(d["words"]) for u, v, d in graph.edges(data=True)}
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=7, rotate=False, ax=ax)

    ax.set_title("Связи тем через общие ключевые слова")
    ax.axis("off")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def save_cooccurrence_plot(graph: nx.Graph, output_path: str, seed: int = 42) -> None:
    """
    Отрисовывает и сохраняет в PNG (300 DPI) граф внутритемной ко-встречаемости n-грамм
    с нормализацией размеров узлов по частоте, толщины рёбер по весу и цветовой легендой тем.
    """
    fig, ax = plt.subplots(figsize=(16, 12))
    if not graph.number_of_edges():
        ax.text(
            0.5, 0.5, "Недостаточно совместных появлений для построения графа",
            ha="center", va="center", fontsize=14
        )
    else:
        pos = nx.spring_layout(graph, seed=seed, k=1.5, iterations=80)
        nodes = list(graph.nodes())
        topics = sorted({graph.nodes[n]["topic"] for n in nodes})

        freqs = [graph.nodes[n]["freq"] for n in nodes]
        min_f, max_f = min(freqs), max(freqs)
        sizes = (
            [350 + 1100 * (f - min_f) / (max_f - min_f) for f in freqs]
            if max_f > min_f else [700] * len(nodes)
        )

        cmap = plt.colormaps.get_cmap("tab20").resampled(max(len(topics), 1))
        t_colors = {t: cmap(i) for i, t in enumerate(topics)}
        n_colors = [t_colors[graph.nodes[n]["topic"]] for n in nodes]

        weights = [d["weight"] for _, _, d in graph.edges(data=True)]
        min_w, max_w = min(weights), max(weights)
        widths = (
            [0.7 + 4.0 * (w - min_w) / (max_w - min_w) for w in weights]
            if max_w > min_w else [1.5] * len(weights)
        )

        nx.draw_networkx_nodes(graph, pos, nodelist=nodes, node_size=sizes, node_color=n_colors, alpha=0.9, ax=ax)
        nx.draw_networkx_edges(graph, pos, width=widths, alpha=0.45, edge_color="gray", ax=ax)
        nx.draw_networkx_labels(
            graph, pos, labels={n: f"{n[1]}\n(тема {n[0]})" for n in nodes}, font_size=8, font_weight="bold", ax=ax
        )

        handles = [
            plt.Line2D([0], [0], marker="o", color="w", label=f"Тема {t}", markerfacecolor=t_colors[t], markersize=9)
            for t in topics
        ]
        ax.legend(handles=handles, loc="best", fontsize=8)

    ax.set_title("Ко-встречаемость n-грамм внутри тем")
    ax.axis("off")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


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

    if not Path(RESULTS_CSV).is_file() or not Path(EMBEDDINGS_NPY).is_file():
        raise FileNotFoundError(
            f"Не найдены входные файлы {RESULTS_CSV} и/или {EMBEDDINGS_NPY}. "
            "Сначала запустите topic_modeling_bigrams.py."
        )

    results_df = pd.read_csv(RESULTS_CSV)
    embeddings = np.load(EMBEDDINGS_NPY)

    if len(results_df) != len(embeddings):
        raise ValueError(
            f"Несовпадение размеров: в {RESULTS_CSV} {len(results_df)} строк, "
            f"а в {EMBEDDINGS_NPY} {len(embeddings)} векторов."
        )

    valid_orig = results_df["original"].fillna("").astype(str).tolist()
    valid_docs = results_df["processed"].fillna("").astype(str).tolist()
    doc_sources = (
        results_df["file"].fillna("").astype(str).tolist()
        if "file" in results_df.columns else None
    )

    keep = [i for i, doc in enumerate(valid_docs) if doc.strip()]
    if len(keep) < len(valid_docs):
        valid_orig = [valid_orig[i] for i in keep]
        valid_docs = [valid_docs[i] for i in keep]
        if doc_sources is not None:
            doc_sources = [doc_sources[i] for i in keep]
        embeddings = embeddings[keep]

    if len(valid_docs) < 15 or len(valid_docs) <= N_NEIGHBORS:
        raise ValueError(
            f"Недостаточно непустых реплик ({len(valid_docs)}). "
            f"Требуется минимум 15 и больше N_NEIGHBORS ({N_NEIGHBORS})."
        )

    seed_topics = normalize_seed_topics(RAW_SEED_TOPICS)
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME) if seed_topics else None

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
        seed_topic_list=seed_topics or None,
        top_n_words=max(30, TOP_N * 2),
        embedding_model=embedding_model,
        calculate_probabilities=False,
        verbose=True
    )

    topics, _ = topic_model.fit_transform(valid_docs, embeddings=embeddings)
    topics = np.asarray(topics, dtype=int)
    topic_info = topic_model.get_topic_info()
    topic_ids = sorted(set(topics[topics != -1]))

    if not topic_ids:
        raise RuntimeError(
            "Guided BERTopic отнёс все реплики к шуму."
            "Попробуйте уменьшить MIN_CLUSTER_SIZE или скорректировать N_NEIGHBORS."
        )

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
    res_cols = {}
    if doc_sources is not None:
        res_cols["Файл"] = doc_sources
    res_cols.update({
        "ID темы": topics,
        "Тема": [topic_names.get(int(t), "Шум / Без темы") for t in topics],
        "Оригинальная реплика": valid_orig,
        "Лемматизированная реплика": valid_docs
    })
    df_results = pd.DataFrame(res_cols)
    df_metrics = pd.DataFrame([metrics])

    print(f"Реплик в анализе:  {metrics['n_docs']}")
    print(f"Выделено тем:      {metrics['n_topics']}")
    print(f"Шумовых реплик:    {metrics['n_outliers']} ({metrics['outlier_ratio_pct']:.1f}%)")
    sil_str = f"{metrics['silhouette_cosine']:.3f}" if metrics["silhouette_cosine"] is not None else "н/д"
    div_str = f"{metrics['topic_diversity']:.3f}" if metrics["topic_diversity"] is not None else "н/д"
    print(f"Silhouette (cos):  {sil_str}")
    print(f"Topic diversity:   {div_str}\n")
    print(df_topics.to_string(index=False))

    topic_graph, shared_words = build_topic_link_graph(topic_keywords)
    co_graph, co_threshold = build_cooccurrence_graph(
        valid_docs, topics, topic_keywords, POST_FILTER, PERCENTILE
    )
    if co_threshold is not None:
        print(f"\nПорог фильтрации рёбер ко-встречаемости ({PERCENTILE}-й перцентиль): {co_threshold:.2f}")

    save_topic_link_plot(topic_graph, "guided_topic_links.png", seed=SEED)
    save_cooccurrence_plot(co_graph, "guided_ngram_cooccurrence.png", seed=SEED)

    df_shared = pd.DataFrame([
        {"Общее слово": w, "Темы": ", ".join(map(str, tids)), "Кол-во тем": len(tids)}
        for w, tids in sorted(shared_words.items(), key=lambda x: len(x[1]), reverse=True)
    ]) if shared_words else pd.DataFrame(columns=["Общее слово", "Темы", "Кол-во тем"])

    df_edges = pd.DataFrame([
        {"Тема": u[0], "N-грамма 1": u[1], "N-грамма 2": v[1], "Совместных реплик": d["weight"]}
        for u, v, d in co_graph.edges(data=True)
    ]).sort_values("Совместных реплик", ascending=False) if co_graph.number_of_edges() else pd.DataFrame(
        columns=["Тема", "N-грамма 1", "N-грамма 2", "Совместных реплик"]
    )

    df_topics.to_csv("guided_topics.csv", index=False, encoding="utf-8-sig")
    df_results.to_csv("guided_results.csv", index=False, encoding="utf-8-sig")
    topic_info.to_csv("guided_topic_info.csv", index=False, encoding="utf-8-sig")
    df_metrics.to_csv("guided_metrics.csv", index=False, encoding="utf-8-sig")
    df_shared.to_csv("guided_shared_keywords.csv", index=False, encoding="utf-8-sig")
    df_edges.to_csv("guided_cooccurrence_edges.csv", index=False, encoding="utf-8-sig")
    save_bertopic_model(topic_model, "guided_bertopic_model", EMBEDDING_MODEL_NAME)

    print("Готово. Сохранены все таблицы, метрики, графики и модель.")


if __name__ == "__main__":
    main()
