"""
Локальное Streamlit-приложение для тематического моделирования интервью (Guided BERTopic).
Эмбеддинги рассчитываются по оригинальным репликам информанта до лемматизации,
после чего кластеризация направляется seed-темами, а ключевые слова и графы
могут перестраиваться под разные диапазоны n-грамм без повторного обучения модели.
"""

import os

# Ограничение пула потоков BLAS до импорта численных библиотек предотвращает
# взаимные блокировки UMAP/HDBSCAN и лишнюю конкуренцию за ядра CPU в Streamlit.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import random
import re
from collections import defaultdict
from functools import lru_cache
from io import BytesIO
from itertools import combinations

import matplotlib.pyplot as plt
import networkx as nx
import nltk
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pymorphy3
import streamlit as st
import torch

from bertopic import BERTopic
from bertopic.vectorizers import ClassTfidfTransformer
from docx import Document
from hdbscan import HDBSCAN
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score
from umap import UMAP


st.set_page_config(page_title="Guided BERTopic — анализ интервью", layout="wide")
st.title("Guided BERTopic: тематическое моделирование интервью")
st.caption(
    "Локальный анализ DOCX-транскриптов с настраиваемыми seed-темами, "
    "стоп-словами, постфильтром и сетевыми графами."
)


CUSTOM_STOP_LEMMAS = {
    "весь", "тот", "этот", "такой", "который", "свой", "сам", "самый",
    "наш", "ваш", "мой", "твой", "мочь", "делать", "говорить", "знать",
    "хотеть", "казаться", "понимать", "сказать", "быть", "стать",
    "называться", "пытаться", "бывать", "попадать", "встречаться",
    "относиться", "давать", "ну", "вот", "так", "типа", "вроде",
    "значит", "короче", "угу", "ага", "блин", "как-то", "наверное",
    "возможно", "действительно", "собственно", "конечно", "кажется",
    "прямо", "очень", "просто", "уже", "ещё", "только", "лишь", "даже",
    "же", "бы", "ли", "ведь", "пусть", "скорый", "скорее", "равный",
    "всякий", "любой", "иной", "прочий", "там", "тут", "здесь", "сейчас",
    "потом", "тогда", "когда", "где", "куда", "откуда", "что", "кто",
    "какой", "почему", "зачем", "как", "сколько", "и", "в", "на", "с",
    "к", "по", "о", "об", "из", "за", "под", "над", "для", "от", "до",
    "через", "он", "она", "оно", "они", "мы", "вы", "я", "ты", "неё",
    "него", "ней", "ним", "них", "вам", "тебя", "себя", "пример",
    "например", "вообще", "вопрос", "момент", "дело", "вещь", "штука",
    "история", "случай", "человек", "люди", "время", "место", "раз",
    "путь", "способ", "вид", "род", "тип", "класс", "это", "всё",
    "либо", "прям", "ой", "нибыть"
}

DEFAULT_POST_FILTER = {
    "весь", "тот", "этот", "такой", "который", "свой", "наш", "ваш",
    "скорый", "скорее", "равный", "всякий", "любой", "иной",
    "называться", "пытаться", "бывать", "попадать", "встречаться",
    "идти", "смотреть", "читать", "писать", "спрашивать", "отвечать",
    "просто", "очень", "уже", "ещё", "только", "лишь", "даже", "ведь",
    "например", "вообще", "вопрос", "момент", "дело", "вещь", "штука",
    "человек", "люди", "время", "место", "раз", "путь", "способ",
    "всё голова", "всё отлично", "плюс минус", "постоянный постоянный",
    "туда сюда", "не не", "не не не", "не особо", "не сильно",
    "не пойти", "не идти", "не ходить", "первый очередь",
    "точка зрение", "год назад", "каждый день", "внутренний ощущение",
    "проблема давление", "первый второй", "пара год", "врач врач",
    "обычно не", "муж муж"
}

DEFAULT_SEED_TOPICS = [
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


@st.cache_resource(show_spinner="Загружаем языковые модели...")
def load_resources():
    """
    Инициализирует и кэширует в памяти процессные ресурсы: морфологический
    анализатор pymorphy3, мультиязычный SentenceTransformer и русские стоп-слова NLTK.
    """
    nltk.download("stopwords", quiet=True)
    morph_analyzer = pymorphy3.MorphAnalyzer()
    embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    return morph_analyzer, embedder, set(stopwords.words("russian"))


try:
    morph, embedding_model, russian_stopwords = load_resources()
except Exception as exc:
    st.error(f"Не удалось инициализировать языковые модели: {exc}")
    st.stop()


@lru_cache(maxsize=50_000)
def get_lemma(token: str) -> str:
    """
    Возвращает начальную форму слова через pymorphy3 с мемоизацией результатов,
    что кратно ускоряет обработку больших корпусов устных интервью.
    """
    return morph.parse(token)[0].normal_form


def set_deterministic_seed(seed: int = 42) -> None:
    """Фиксирует генераторы случайных чисел Python, NumPy и PyTorch для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def extract_utterances(file_bytes: bytes, min_len: int) -> list[str]:
    """
    Извлекает из DOCX-файла реплики информанта с префиксом «И:» (включая текст внутри таблиц)
    и отбрасывает реплики короче заданного порога символов min_len.
    """
    doc = Document(BytesIO(file_bytes))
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
    Токенизирует кириллический текст, приводит слова к нормальной форме и удаляет стоп-слова.
    Частица «не» принудительно сохраняется, чтобы не терять смысловые отрицания в биграммах.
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


def parse_seed_topics(text: str) -> list[list[str]]:
    """
    Преобразует пользовательский текст с seed-темами (одна тема на строку, фразы через запятую)
    в список лемматизированных списков фраз, согласованных со словарём BERTopic.
    """
    parsed = []
    for line in text.splitlines():
        phrases = [x.strip().lower() for x in line.split(",") if x.strip()]
        topic_phrases = []
        for phrase in phrases:
            lemmas = [get_lemma(t) for t in re.findall(r"[а-яё]+", phrase)]
            if lemmas:
                topic_phrases.append(" ".join(lemmas))
        if topic_phrases:
            parsed.append(topic_phrases)
    return parsed


def extract_keywords(
    docs: list[str],
    topic_ids: list[int],
    topics: np.ndarray,
    post_filter: set[str],
    top_n: int,
    ngram_range: tuple[int, int],
    min_df: int = 1
) -> dict[int, list[tuple[str, float]]]:
    """
    Рассчитывает веса c-TF-IDF по уже сформированным кластерам для произвольного диапазона n-грамм.
    Если заданный порог min_df оказывается слишком строгим для числа тем, автоматически откатывается к min_df=1.
    """
    class_docs, class_ids = [], []
    for tid in topic_ids:
        texts = [docs[i] for i, t in enumerate(topics) if t == tid and docs[i].strip()]
        if texts:
            class_docs.append(" ".join(texts))
            class_ids.append(tid)

    output = {tid: [] for tid in topic_ids}
    if not class_docs:
        return output

    for df_val in (max(1, int(min_df)), 1):
        try:
            vec = CountVectorizer(
                ngram_range=ngram_range,
                min_df=df_val,
                max_features=5000,
                token_pattern=r"(?u)\b\w+\b"
            )
            counts = vec.fit_transform(class_docs)
            break
        except ValueError:
            if df_val == 1:
                return output

    ctfidf = ClassTfidfTransformer().fit_transform(counts)
    terms = vec.get_feature_names_out()

    for row_idx, tid in enumerate(class_ids):
        row = ctfidf.getrow(row_idx)
        ranked = sorted(zip(terms[row.indices], row.data), key=lambda x: x[1], reverse=True)
        cleaned = [
            (str(w), float(score))
            for w, score in ranked
            if len(w) > 1 and w not in post_filter and not w.startswith("не не")
        ]
        output[tid] = cleaned[:top_n]
    return output


def build_graphs(
    docs: list[str],
    topics: np.ndarray,
    keywords: dict[int, list[tuple[str, float]]],
    post_filter: set[str],
    percentile: int
):
    """
    Строит два сетевых графа и заранее вычисляет для них координаты узлов (spring_layout):
    1) граф связей между темами через общие ключевые n-граммы;
    2) граф ко-встречаемости ключевых n-грамм в репликах внутри каждой темы с фильтрацией по перцентилю веса.
    """
    word_to_topics = defaultdict(set)
    for tid, items in keywords.items():
        for word, _ in items:
            word_to_topics[word].add(tid)

    shared = {w: sorted(tids) for w, tids in word_to_topics.items() if len(tids) >= 2}

    topic_graph = nx.Graph()
    topic_graph.add_nodes_from(keywords.keys())
    for word, tids in shared.items():
        for u, v in combinations(tids, 2):
            if topic_graph.has_edge(u, v):
                topic_graph[u][v]["words"].append(word)
                topic_graph[u][v]["weight"] += 1
            else:
                topic_graph.add_edge(u, v, words=[word], weight=1)

    topic_pos = nx.spring_layout(topic_graph, seed=42, k=1.2) if topic_graph.number_of_nodes() else {}

    co_graph = nx.Graph()
    for tid, items in keywords.items():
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
    co_pos = nx.spring_layout(co_graph, seed=42, k=1.5, iterations=80) if co_graph.number_of_nodes() else {}

    return topic_graph, topic_pos, shared, co_graph, co_pos, threshold


def render_topic_graphs(graph: nx.Graph, pos: dict):
    """
    Формирует интерактивную Plotly-фигуру, готовый HTML-буфер и растровый PNG (300 DPI)
    для графа связей тем по заранее рассчитанным координатам вершин.
    """
    if not graph.number_of_nodes():
        empty_fig = go.Figure().update_layout(title="Нет данных")
        return empty_fig, b"", b""

    fig_pl = go.Figure()
    for u, v, d in graph.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        words = ", ".join(d["words"])
        fig_pl.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1], mode="lines",
            line=dict(width=1.5 + min(d["weight"], 5) * 0.5, color="#888"),
            hoverinfo="skip", showlegend=False
        ))
        fig_pl.add_trace(go.Scatter(
            x=[(x0 + x1) / 2], y=[(y0 + y1) / 2], mode="markers",
            marker=dict(size=14, color="rgba(0,0,0,0.01)"),
            hovertemplate=f"Общие слова: {words}<extra></extra>", showlegend=False
        ))

    nodes = list(graph.nodes())
    fig_pl.add_trace(go.Scatter(
        x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes],
        mode="markers+text", text=[f"Тема {n}" for n in nodes], textposition="top center",
        marker=dict(size=28, color="lightcoral", line=dict(width=1, color="#555")),
        hoverinfo="text", showlegend=False
    ))
    fig_pl.update_layout(
        title="Связи тем через общие ключевые слова", height=600,
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis=dict(visible=False), yaxis=dict(visible=False), hovermode="closest"
    )
    html_bytes = fig_pl.to_html(include_plotlyjs=True, full_html=True).encode("utf-8")

    fig_mp, ax = plt.subplots(figsize=(14, 9))
    if not graph.number_of_edges():
        ax.text(0.5, 0.5, "Нет общих ключевых слов между темами", ha="center", va="center", fontsize=14)
    else:
        nx.draw_networkx_nodes(graph, pos, node_size=1800, node_color="lightcoral", alpha=0.9, ax=ax)
        nx.draw_networkx_labels(
            graph, pos, labels={n: f"Тема {n}" for n in nodes}, font_size=10, font_weight="bold", ax=ax
        )
        nx.draw_networkx_edges(graph, pos, width=2, alpha=0.6, edge_color="gray", ax=ax)
        edge_labels = {(u, v): ", ".join(d["words"]) for u, v, d in graph.edges(data=True)}
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_size=7, rotate=False, ax=ax)
    ax.set_title("Связи тем через общие ключевые слова")
    ax.axis("off")

    buf = BytesIO()
    fig_mp.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig_mp)
    return fig_pl, html_bytes, buf.getvalue()


def render_co_graphs(graph: nx.Graph, pos: dict):
    """
    Формирует интерактивную Plotly-фигуру, готовый HTML-буфер и растровый PNG (300 DPI)
    для графа внутритемной ко-встречаемости n-грамм.
    """
    if not graph.number_of_edges():
        empty_fig = go.Figure().update_layout(title="Недостаточно совместных появлений")
        return empty_fig, b"", b""

    nodes = list(graph.nodes())
    topics = sorted({graph.nodes[n]["topic"] for n in nodes})
    palette = [
        "#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A",
        "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52"
    ]

    fig_pl = go.Figure()
    for u, v, d in graph.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        w = d["weight"]
        fig_pl.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1], mode="lines",
            line=dict(width=0.7 + min(w, 10) * 0.25, color="#999"),
            hoverinfo="skip", showlegend=False
        ))
        fig_pl.add_trace(go.Scatter(
            x=[(x0 + x1) / 2], y=[(y0 + y1) / 2], mode="markers",
            marker=dict(size=14, color="rgba(0,0,0,0.01)"),
            hovertemplate=f"Совместных реплик: {w}<extra></extra>", showlegend=False
        ))

    for idx, tid in enumerate(topics):
        group = [n for n in nodes if graph.nodes[n]["topic"] == tid]
        freqs = [graph.nodes[n]["freq"] for n in group]
        fig_pl.add_trace(go.Scatter(
            x=[pos[n][0] for n in group], y=[pos[n][1] for n in group],
            mode="markers+text", text=[n[1] for n in group], textposition="top center",
            marker=dict(size=[12 + min(f, 30) for f in freqs], color=palette[idx % len(palette)]),
            hovertext=[f"Тема {tid}<br>{n[1]}<br>Частота: {graph.nodes[n]['freq']}" for n in group],
            hoverinfo="text", name=f"Тема {tid}"
        ))
    fig_pl.update_layout(
        title="Ко-встречаемость n-грамм внутри тем", height=700,
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis=dict(visible=False), yaxis=dict(visible=False), hovermode="closest"
    )
    html_bytes = fig_pl.to_html(include_plotlyjs=True, full_html=True).encode("utf-8")

    fig_mp, ax = plt.subplots(figsize=(16, 12))
    freqs = [graph.nodes[n]["freq"] for n in nodes]
    min_f, max_f = min(freqs), max(freqs)
    sizes = [350 + 1100 * (f - min_f) / (max_f - min_f) for f in freqs] if max_f > min_f else [700] * len(nodes)

    cmap = plt.colormaps.get_cmap("tab20").resampled(max(len(topics), 1))
    t_colors = {t: cmap(i) for i, t in enumerate(topics)}
    n_colors = [t_colors[graph.nodes[n]["topic"]] for n in nodes]

    weights = [d["weight"] for _, _, d in graph.edges(data=True)]
    min_w, max_w = min(weights), max(weights)
    widths = [0.7 + 4.0 * (w - min_w) / (max_w - min_w) for w in weights] if max_w > min_w else [1.5] * len(weights)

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

    buf = BytesIO()
    fig_mp.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig_mp)
    return fig_pl, html_bytes, buf.getvalue()


def build_excel_export(stats_df: pd.DataFrame, variants: dict) -> bytes:
    """Собирает итоговую статистику файлов, таблицы тем, реплик и рёбер обоих вариантов в единый XLSX-буфер."""
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        stats_df.to_excel(writer, sheet_name="Статистика файлов", index=False)
        for key in ("v1", "v2"):
            vr = variants[key]
            vr["df_topics"].to_excel(writer, sheet_name=f"Темы_{key}", index=False)
            vr["df_replies"].to_excel(writer, sheet_name=f"Реплики_{key}", index=False)
            vr["df_shared"].to_excel(writer, sheet_name=f"Связи_{key}", index=False)
            vr["df_edges"].to_excel(writer, sheet_name=f"Ко-встреч_{key}", index=False)
    return buf.getvalue()


with st.sidebar:
    st.header("Настройки анализа")

    min_utterance_length = st.number_input(
        "Минимальная длина реплики",
        min_value=1, max_value=500, value=12, step=1,
        help="Короткие реплики короче этого порога не попадут в анализ (символы)."
    )

    min_cluster_size = st.slider(
        "HDBSCAN: min_cluster_size",
        min_value=3, max_value=30, value=10,
        help="Минимальное число реплик, необходимое HDBSCAN для формирования кластера."
    )
    min_samples = st.slider(
        "HDBSCAN: min_samples",
        min_value=1, max_value=10, value=2,
        help="Минимум соседей для оценки плотности. Больше значение — строже выделение кластеров."
    )
    n_neighbors = st.slider(
        "UMAP: n_neighbors",
        min_value=5, max_value=30, value=16,
        help="Число ближайших соседей UMAP. Меньше — больше внимания локальным структурам, больше — общей структуре данных."
    )

    st.divider()
    st.subheader("Два варианта n-грамм для таблиц и графов")
    range_options = {
        "Униграммы (1–1)": (1, 1),
        "Униграммы и биграммы (1–2)": (1, 2),
        "Униграммы–триграммы (1–3)": (1, 3),
        "Только биграммы (2–2)": (2, 2),
        "Биграммы и триграммы (2–3)": (2, 3),
        "Только триграммы (3–3)": (3, 3)
    }
    range1_label = st.selectbox(
        "Вариант 1", list(range_options), index=0,
        help="Диапазон n-грамм для первого набора ключевых слов и двух графов."
    )
    range2_label = st.selectbox(
        "Вариант 2", list(range_options), index=4,
        help="Диапазон n-грамм для второго набора ключевых слов и двух графов."
    )

    min_df = st.number_input(
        "CountVectorizer: min_df",
        min_value=1, max_value=20, value=2, step=1,
        help="Минимальное число документов (или тем при пересчёте вариантов), в которых должна встретиться n-грамма."
    )
    top_n = st.slider(
        "Количество ключевых n-грамм на тему",
        min_value=5, max_value=30, value=15,
        help="Сколько наиболее значимых ключевых n-грамм показывать для каждой темы и использовать в графах."
    )

    st.divider()
    st.subheader("Стоп-слова")
    default_stops = (russian_stopwords | CUSTOM_STOP_LEMMAS) - {"не"}
    stop_words_text = st.text_area(
        "Одно слово или выражение на строку",
        value="\n".join(sorted(default_stops)),
        height=200,
        help="Слова удаляются при лемматизации до тематического моделирования. Отрицание «не» сохраняется автоматически.",
        key="stop_words_text"
    )

    st.subheader("Постфильтр")
    post_filter_text = st.text_area(
        "Слова и фразы для исключения из ключевых слов и графиков",
        value="\n".join(sorted(DEFAULT_POST_FILTER)),
        height=160,
        help="Исключает указанные слова и фразы из списка ключевых слов и графов; распределение реплик по темам не меняет.",
        key="post_filter_text"
    )

    st.divider()
    st.subheader("Seed-темы")
    seed_text = st.text_area(
        "Темы отделяйте пробелом и началом новой строки; слова и фразы разделяйте запятыми",
        value="\n".join(", ".join(t) for t in DEFAULT_SEED_TOPICS),
        height=300,
        help="Списки слов и выражений, задающие BERTopic тематические ориентиры (по одной теме на строку).",
        key="seed_topics_text"
    )

    st.divider()
    st.subheader("Настройки графа ко-встречаемости")
    percentile = st.slider(
        "Перцентиль фильтрации рёбер",
        min_value=50, max_value=99, value=95,
        help="Остаются рёбра с весом не ниже выбранного перцентиля."
    )


uploaded_files = st.file_uploader(
    "Загрузите DOCX-транскрипты (реплики информанта с маркером «И:»)",
    type=["docx"],
    accept_multiple_files=True
)

if st.button("Запустить тематическое моделирование", type="primary", use_container_width=True):
    if not uploaded_files:
        st.error("Загрузите хотя бы один DOCX-файл.")
        st.stop()

    valid_orig, doc_sources, file_stats = [], [], []
    for f in uploaded_files:
        try:
            utterances = extract_utterances(f.getvalue(), int(min_utterance_length))
        except Exception as exc:
            st.warning(f"Пропущен повреждённый или неподдерживаемый файл «{f.name}»: {exc}")
            continue
        valid_orig.extend(utterances)
        doc_sources.extend([f.name] * len(utterances))
        file_stats.append({"Файл": f.name, "Реплик информанта": len(utterances)})

    if len(valid_orig) < 15 or len(valid_orig) <= n_neighbors:
        st.error(
            f"Недостаточно реплик ({len(valid_orig)}). "
            f"Требуется минимум 15 и строго больше UMAP n_neighbors ({n_neighbors})."
        )
        st.stop()

    stop_words = {w.strip().lower() for w in stop_words_text.splitlines() if w.strip()} - {"не"}
    seed_topic_list = parse_seed_topics(seed_text)
    if not seed_topic_list:
        st.error("Не удалось распознать seed-темы. Проверьте формат ввода.")
        st.stop()

    set_deterministic_seed(42)
    progress = st.progress(10, text="Считаем эмбеддинги исходных реплик...")

    try:
        embeddings = embedding_model.encode(
            valid_orig, show_progress_bar=False, batch_size=32, convert_to_numpy=True
        )

        progress.progress(40, text="Лемматизируем реплики...")
        valid_docs = [lemmatize_text(t, stop_words) for t in valid_orig]
        keep = [i for i, t in enumerate(valid_docs) if t.strip()]

        if len(keep) < 15 or len(keep) <= n_neighbors:
            st.error(
                f"После лемматизации осталось слишком мало непустых реплик ({len(keep)}). "
                "Ослабьте список стоп-слов или уменьшите n_neighbors."
            )
            st.stop()

        valid_orig = [valid_orig[i] for i in keep]
        valid_docs = [valid_docs[i] for i in keep]
        doc_sources = [doc_sources[i] for i in keep]
        embeddings = embeddings[keep]

        progress.progress(65, text="Обучаем Guided BERTopic...")
        topic_model = BERTopic(
            language="multilingual",
            umap_model=UMAP(
                n_neighbors=int(n_neighbors),
                n_components=5,
                min_dist=0.1,
                metric="cosine",
                random_state=42,
                unique=True
            ),
            hdbscan_model=HDBSCAN(
                min_cluster_size=int(min_cluster_size),
                min_samples=int(min_samples),
                metric="euclidean",
                cluster_selection_method="eom",
                prediction_data=True
            ),
            vectorizer_model=CountVectorizer(
                ngram_range=(1, 3),
                min_df=int(min_df),
                max_features=2000,
                token_pattern=r"(?u)\b\w+\b"
            ),
            seed_topic_list=seed_topic_list,
            top_n_words=max(25, int(top_n)),
            embedding_model=embedding_model,
            calculate_probabilities=False,
            verbose=False
        )

        topics, _ = topic_model.fit_transform(valid_docs, embeddings=embeddings)
        topics = np.asarray(topics, dtype=int)
        topic_ids = sorted(set(topics[topics != -1]))

        if not topic_ids:
            st.error("Модель отнесла все реплики к шуму (-1). Попробуйте уменьшить min_cluster_size.")
            st.stop()

        mask = topics != -1
        silhouette = None
        if len(topic_ids) >= 2 and np.sum(mask) > len(topic_ids):
            try:
                silhouette = float(silhouette_score(embeddings[mask], topics[mask], metric="cosine"))
            except ValueError:
                silhouette = None

        st.session_state["core"] = {
            "docs": valid_docs,
            "orig": valid_orig,
            "sources": doc_sources,
            "topics": topics,
            "topic_ids": topic_ids,
            "stats": pd.DataFrame(file_stats),
            "silhouette": silhouette
        }
        st.session_state.pop("variants", None)
        st.session_state.pop("excel_bytes", None)
        progress.progress(100, text="Готово!")

    except Exception as exc:
        progress.empty()
        st.error(f"Ошибка при выполнении тематического моделирования: {exc}")
        st.stop()


if "core" in st.session_state:
    core = st.session_state["core"]
    rebuild = st.button(
        "Перестроить таблицы и оба графа",
        use_container_width=True,
        help="Пересчитывает ключевые слова, таблицы и оба графа по сохранённым темам без перезапуска нейросети и BERTopic."
    )

    if rebuild or "variants" not in st.session_state:
        post_filter = {w.strip().lower() for w in post_filter_text.splitlines() if w.strip()}
        variants = {}

        for key, label in (("v1", range1_label), ("v2", range2_label)):
            kw = extract_keywords(
                core["docs"], core["topic_ids"], core["topics"],
                post_filter, int(top_n), range_options[label], int(min_df)
            )
            t_graph, t_pos, shared, co_graph, co_pos, thresh = build_graphs(
                core["docs"], core["topics"], kw, post_filter, int(percentile)
            )

            fig_t_pl, html_t, png_t = render_topic_graphs(t_graph, t_pos)
            fig_co_pl, html_co, png_co = render_co_graphs(co_graph, co_pos)

            topic_names = {-1: "Шум / Без темы"}
            topic_rows = []
            for tid in core["topic_ids"]:
                words = [w for w, _ in kw[tid]]
                name = " | ".join(words[:8]) if words else f"Тема {tid}"
                topic_names[tid] = name
                topic_rows.append({
                    "ID темы": int(tid),
                    "Реплик": int(np.sum(core["topics"] == tid)),
                    "Ключевые слова": " | ".join(words),
                    "Название темы": name
                })

            df_shared = pd.DataFrame([
                {"Общее слово": w, "Темы": ", ".join(map(str, tids)), "Кол-во тем": len(tids)}
                for w, tids in sorted(shared.items(), key=lambda x: len(x[1]), reverse=True)
            ]) if shared else pd.DataFrame(columns=["Общее слово", "Темы", "Кол-во тем"])

            df_edges = pd.DataFrame([
                {"Тема": u[0], "N-грамма 1": u[1], "N-грамма 2": v[1], "Совместных реплик": d["weight"]}
                for u, v, d in co_graph.edges(data=True)
            ]).sort_values("Совместных реплик", ascending=False) if co_graph.number_of_edges() else pd.DataFrame(
                columns=["Тема", "N-грамма 1", "N-грамма 2", "Совместных реплик"]
            )

            all_terms = [w for tid in core["topic_ids"] for w, _ in kw[tid]]
            variants[key] = {
                "label": label,
                "df_topics": pd.DataFrame(topic_rows),
                "df_replies": pd.DataFrame({
                    "Файл": core["sources"],
                    "ID темы": core["topics"],
                    "Тема": [topic_names[t] for t in core["topics"]],
                    "Оригинальная реплика": core["orig"],
                    "Лемматизированная реплика": core["docs"]
                }),
                "df_shared": df_shared,
                "df_edges": df_edges,
                "thresh": thresh,
                "diversity": len(set(all_terms)) / len(all_terms) if all_terms else None,
                "fig_t_pl": fig_t_pl, "html_t": html_t, "png_t": png_t,
                "fig_co_pl": fig_co_pl, "html_co": html_co, "png_co": png_co
            }

        st.session_state["variants"] = variants
        st.session_state["excel_bytes"] = build_excel_export(core["stats"], variants)

    variants = st.session_state["variants"]
    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    n_docs = len(core["docs"])
    n_out = int(np.sum(core["topics"] == -1))
    c1.metric("Реплик в анализе", n_docs)
    c2.metric("Выделено тем", len(core["topic_ids"]))
    c3.metric("Шум", f"{n_out} ({n_out / n_docs * 100:.1f}%)")
    c4.metric("Силуэт", f"{core['silhouette']:.3f}" if core["silhouette"] is not None else "н/д")

    tabs = st.tabs(["Вариант 1", "Вариант 2", "Экспорт в Excel"])
    for idx, key in enumerate(("v1", "v2")):
        with tabs[idx]:
            vr = variants[key]
            title_str = (
                f"{vr['label']} (Topic diversity: {vr['diversity']:.3f})"
                if vr["diversity"] is not None else vr["label"]
            )
            st.subheader(title_str)
            st.dataframe(vr["df_topics"], use_container_width=True, hide_index=True)
            st.dataframe(vr["df_replies"], use_container_width=True, hide_index=True)

            st.subheader("1. Связи тем через общие ключевые слова")
            st.plotly_chart(vr["fig_t_pl"], use_container_width=True)
            col1, col2 = st.columns(2)
            if vr["html_t"]:
                col1.download_button(
                    "Скачать HTML", vr["html_t"], f"topic_links_{key}.html", "text/html", key=f"h1_{key}"
                )
            if vr["png_t"]:
                col2.download_button(
                    "Скачать PNG", vr["png_t"], f"topic_links_{key}.png", "image/png", key=f"p1_{key}"
                )
            if not vr["df_shared"].empty:
                st.dataframe(vr["df_shared"], use_container_width=True, hide_index=True)

            st.divider()
            st.subheader("2. Граф ко-встречаемости n-грамм")
            if vr["thresh"] is not None:
                st.caption(f"Порог отсечения связей: {vr['thresh']:.2f}")
            st.plotly_chart(vr["fig_co_pl"], use_container_width=True)
            col3, col4 = st.columns(2)
            if vr["html_co"]:
                col3.download_button(
                    "Скачать HTML", vr["html_co"], f"cooccurrence_{key}.html", "text/html", key=f"h2_{key}"
                )
            if vr["png_co"]:
                col4.download_button(
                    "Скачать PNG", vr["png_co"], f"cooccurrence_{key}.png", "image/png", key=f"p2_{key}"
                )
            if not vr["df_edges"].empty:
                st.dataframe(vr["df_edges"], use_container_width=True, hide_index=True)

    with tabs[2]:
        st.download_button(
            "Скачать все таблицы (Excel)",
            st.session_state["excel_bytes"],
            "bertopic_results.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )
