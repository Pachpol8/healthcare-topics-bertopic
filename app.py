# -*- coding: utf-8 -*-
"""
Guided BERTopic для тематического анализа интервью.
Локальное Streamlit-приложение.

Порядок обработки:
1. Извлекаем оригинальные реплики информанта из DOCX.
2. Считаем SentenceTransformer-эмбеддинги по оригинальным репликам.
3. После этого лемматизируем реплики, сохраняя отрицание «не».
4. Передаём лемматизированный текст в BERTopic/CountVectorizer,
   а заранее рассчитанные эмбеддинги оригинального текста — через embeddings=.

Запуск:
    streamlit run app.py
"""

import os

# Ограничение числа потоков BLAS до импорта numpy/sklearn
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from collections import defaultdict
from io import BytesIO
import re
import random

import matplotlib.pyplot as plt
import networkx as nx
import nltk
import numpy as np
import pandas as pd
import streamlit as st
import torch
import pymorphy3

from bertopic import BERTopic
from bertopic.vectorizers import ClassTfidfTransformer
from docx import Document
from hdbscan import HDBSCAN
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import silhouette_score
import plotly.graph_objects as go
from umap import UMAP


# ============================================================
# НАСТРОЙКИ СТРАНИЦЫ
# ============================================================

st.set_page_config(
    page_title="Guided BERTopic — анализ интервью",
    layout="wide"
)

st.title("Guided BERTopic: тематическое моделирование интервью")
st.caption(
    "Локальный анализ DOCX-транскриптов с настраиваемыми seed-темами, "
    "стоп-словами, постфильтром и сетевыми графами."
)


# ============================================================
# СТАНДАРТНЫЕ СЛОВАРИ
# ============================================================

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
    "либо", "прям", "ой", "нибыть", "всё голова", "всё отлично",
    "плюс минус", "постоянный постоянный", "туда сюда",
    "не не", "не не не"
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


# ============================================================
# РЕСУРСЫ
# ============================================================

@st.cache_resource(show_spinner="Загружаем языковые ресурсы и модель...")
def load_resources():
    nltk.download("stopwords", quiet=True)
    morph_analyzer = pymorphy3.MorphAnalyzer()
    embedding_model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    return morph_analyzer, embedding_model


try:
    morph, embedding_model = load_resources()
    russian_stopwords = set(stopwords.words("russian"))
except Exception as exc:
    st.error(f"Не удалось загрузить языковые ресурсы: {exc}")
    st.stop()


# ============================================================
# ФУНКЦИИ ОБРАБОТКИ
# ============================================================

def extract_informant_utterances(file_bytes):
    """Извлекает абзацы, начинающиеся с маркера И:."""
    doc = Document(BytesIO(file_bytes))
    utterances = []

    # Обычные абзацы
    paragraphs = [p.text for p in doc.paragraphs]

    # Также проверяем таблицы DOCX
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                paragraphs.extend(p.text for p in cell.paragraphs)

    for paragraph in paragraphs:
        line = paragraph.strip()
        if re.match(r"^\s*И\s*:", line, flags=re.IGNORECASE):
            text = re.sub(r"^\s*И\s*:\s*", "", line, flags=re.IGNORECASE).strip()
            if len(text) >= 12:
                utterances.append(text)

    return utterances


def parse_lines_to_set(text):
    return {
        item.strip().lower()
        for item in text.splitlines()
        if item.strip()
    }


def lemmatize_text(text, morph_analyzer, stop_words):
    """
    Лемматизирует текст после расчёта эмбеддингов.
    Отрицание «не» сохраняется даже при наличии в стоп-словах.
    """
    tokens = re.findall(r"[а-яё]+", text.lower())
    lemmas = []

    for token in tokens:
        if len(token) < 2:
            continue
        lemma = morph_analyzer.parse(token)[0].normal_form
        if lemma == "не" or lemma not in stop_words:
            lemmas.append(lemma)

    return " ".join(lemmas)


def is_valid_ngram(ngram, post_filter):
    """Не удаляем выражения с «не» автоматически."""
    normalized = ngram.strip().lower()
    if len(normalized) < 2:
        return False
    if normalized in post_filter:
        return False
    return True


def parse_seed_topics(text, morph_analyzer):
    """
    Одна тема на строку; элементы темы разделяются запятыми.
    Введённые слова лемматизируются тем же анализатором.
    """
    parsed = []
    for line in text.splitlines():
        phrases = [x.strip().lower() for x in line.split(",") if x.strip()]
        topic_phrases = []
        for phrase in phrases:
            lemmas = []
            for token in re.findall(r"[а-яё]+", phrase):
                lemmas.append(morph_analyzer.parse(token)[0].normal_form)
            if lemmas:
                topic_phrases.append(" ".join(lemmas))
        if topic_phrases:
            parsed.append(topic_phrases)
    return parsed


def seed_topics_to_text(seed_topics):
    return "\n".join(", ".join(topic) for topic in seed_topics)


def build_topic_keywords(topic_model, topic_ids, post_filter, top_n=15):
    result = {}
    for topic_id in topic_ids:
        raw = topic_model.get_topic(int(topic_id)) or []
        clean = [
            (word, score)
            for word, score in raw
            if is_valid_ngram(word, post_filter)
            and not word.startswith("не не")
        ]
        clean.sort(key=lambda item: item[1], reverse=True)
        result[int(topic_id)] = clean[:top_n]
    return result


def build_keywords_for_range(processed_docs, topic_ids, topics, post_filter, top_n, ngram_range, min_df=1):
    """Строит отдельное c-TF-IDF-представление уже готовых кластеров."""
    class_docs = []
    class_ids = []
    for topic_id in topic_ids:
        texts = [processed_docs[i] for i, assigned in enumerate(topics)
                 if int(assigned) == int(topic_id) and processed_docs[i].strip()]
        if texts:
            class_docs.append(" ".join(texts))
            class_ids.append(int(topic_id))

    if not class_docs:
        return {int(t): [] for t in topic_ids}

    vectorizer = CountVectorizer(
        ngram_range=ngram_range,
        min_df=max(1, int(min_df)),
        max_features=5000,
        token_pattern=r"(?u)\b\w+\b"
    )
    try:
        counts = vectorizer.fit_transform(class_docs)
    except ValueError:
        vectorizer = CountVectorizer(
            ngram_range=ngram_range, min_df=1, max_features=5000,
            token_pattern=r"(?u)\b\w+\b"
        )
        try:
            counts = vectorizer.fit_transform(class_docs)
        except ValueError:
            return {int(t): [] for t in topic_ids}

    ctfidf = ClassTfidfTransformer().fit_transform(counts)
    terms = vectorizer.get_feature_names_out()
    output = {int(t): [] for t in topic_ids}
    for row_idx, topic_id in enumerate(class_ids):
        row = ctfidf.getrow(row_idx)
        ranked = sorted(zip(terms[row.indices], row.data), key=lambda x: x[1], reverse=True)
        cleaned = [(str(w), float(score)) for w, score in ranked
                   if is_valid_ngram(str(w), post_filter) and not str(w).startswith("не не")]
        output[topic_id] = cleaned[:int(top_n)]
    return output


def make_topic_link_graph(topic_keywords):
    word_to_topics = defaultdict(list)
    for topic_id, items in topic_keywords.items():
        for word, _ in items:
            word_to_topics[word].append(topic_id)

    shared = {
        word: sorted(set(topic_ids))
        for word, topic_ids in word_to_topics.items()
        if len(set(topic_ids)) >= 2
    }

    graph = nx.Graph()
    for topic_id in topic_keywords:
        graph.add_node(topic_id)

    for word, topic_ids in shared.items():
        for i in range(len(topic_ids)):
            for j in range(i + 1, len(topic_ids)):
                t1, t2 = topic_ids[i], topic_ids[j]
                if graph.has_edge(t1, t2):
                    graph[t1][t2]["words"].append(word)
                    graph[t1][t2]["weight"] += 1
                else:
                    graph.add_edge(t1, t2, words=[word], weight=1)

    return graph, shared


def make_cooccurrence_graph(
    processed_docs,
    topic_ids,
    topic_keywords,
    post_filter,
    percentile=95
):
    """
    Узел — пара (topic_id, ngram), поэтому одна n-грамма,
    встречающаяся в разных темах, не теряет принадлежность к теме.
    Совместная встречаемость считается только внутри одной темы.
    """
    graph = nx.Graph()

    for topic_id, items in topic_keywords.items():
        terms = [word for word, _ in items if is_valid_ngram(word, post_filter)]
        if not terms:
            continue

        doc_indices = [
            i for i, assigned_topic in enumerate(topic_ids)
            if int(assigned_topic) == int(topic_id)
        ]
        if not doc_indices:
            continue

        docs_for_topic = [processed_docs[i] for i in doc_indices]

        # Фиксированный словарь позволяет корректно учитывать и униграммы,
        # и биграммы, и триграммы.
        # Важно: для фиксированного словаря с биграммами/триграммами
        # анализатор тоже должен строить n-граммы нужной длины. Иначе
        # CountVectorizer по умолчанию ищет только униграммы и матрица
        # для словаря биграмм получается нулевой.
        max_term_n = max(len(term.split()) for term in terms)
        vectorizer = CountVectorizer(
            vocabulary={term: idx for idx, term in enumerate(terms)},
            binary=True,
            ngram_range=(1, max_term_n),
            token_pattern=r"(?u)\b\w+\b"
        )
        matrix = vectorizer.transform(docs_for_topic)
        co_matrix = (matrix.T @ matrix).toarray()

        term_freq = np.asarray(matrix.sum(axis=0)).ravel()

        for idx, term in enumerate(terms):
            graph.add_node(
                (int(topic_id), term),
                topic=int(topic_id),
                ngram=term,
                freq=int(term_freq[idx])
            )

        for i in range(len(terms)):
            for j in range(i + 1, len(terms)):
                weight = int(co_matrix[i, j])
                if weight > 0:
                    graph.add_edge(
                        (int(topic_id), terms[i]),
                        (int(topic_id), terms[j]),
                        weight=weight
                    )

    weights = [data["weight"] for _, _, data in graph.edges(data=True)]
    threshold = None

    if weights:
        threshold = float(np.percentile(weights, percentile))
        remove_edges = [
            (u, v) for u, v, data in graph.edges(data=True)
            if data["weight"] < threshold
        ]
        graph.remove_edges_from(remove_edges)

    isolated = [node for node, degree in graph.degree() if degree == 0]
    graph.remove_nodes_from(isolated)

    return graph, threshold


def draw_topic_graph(graph, shared_words):
    fig, ax = plt.subplots(figsize=(15, 10))
    if graph.number_of_edges() == 0:
        ax.text(
            0.5, 0.5,
            "Нет общих ключевых слов между темами",
            ha="center", va="center", fontsize=14
        )
        ax.axis("off")
        fig.tight_layout()
        return fig

    pos = nx.spring_layout(graph, seed=42, k=1.2)
    nx.draw_networkx_nodes(
        graph, pos, node_size=1800,
        node_color="lightcoral", alpha=0.9, ax=ax
    )
    nx.draw_networkx_labels(
        graph, pos,
        labels={node: f"Тема {node}" for node in graph.nodes()},
        font_size=10, font_weight="bold", ax=ax
    )
    nx.draw_networkx_edges(
        graph, pos, width=2, alpha=0.6,
        edge_color="gray", ax=ax
    )
    edge_labels = {
        (u, v): ", ".join(data["words"])
        for u, v, data in graph.edges(data=True)
    }
    nx.draw_networkx_edge_labels(
        graph, pos, edge_labels=edge_labels,
        font_size=7, rotate=False, ax=ax
    )
    ax.set_title("Связи тем через общие ключевые слова")
    ax.axis("off")
    fig.tight_layout()
    return fig


def draw_cooccurrence_graph(graph):
    fig, ax = plt.subplots(figsize=(18, 14))
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        ax.text(
            0.5, 0.5,
            "Недостаточно совместных появлений для построения графа",
            ha="center", va="center", fontsize=14
        )
        ax.axis("off")
        fig.tight_layout()
        return fig

    pos = nx.spring_layout(graph, seed=42, k=1.5, iterations=80)

    nodes = list(graph.nodes())
    frequencies = [graph.nodes[node].get("freq", 1) for node in nodes]
    min_f, max_f = min(frequencies), max(frequencies)
    if max_f > min_f:
        sizes = [
            350 + 1100 * (freq - min_f) / (max_f - min_f)
            for freq in frequencies
        ]
    else:
        sizes = [700] * len(nodes)

    topic_values = sorted({graph.nodes[node]["topic"] for node in nodes})
    cmap = plt.colormaps.get_cmap("tab20").resampled(max(len(topic_values), 1))
    topic_colors = {
        topic: cmap(i) for i, topic in enumerate(topic_values)
    }
    node_colors = [
        topic_colors[graph.nodes[node]["topic"]]
        for node in nodes
    ]

    edge_weights = [
        data["weight"] for _, _, data in graph.edges(data=True)
    ]
    min_w, max_w = min(edge_weights), max(edge_weights)
    if max_w > min_w:
        widths = [
            0.7 + 4.0 * (w - min_w) / (max_w - min_w)
            for w in edge_weights
        ]
    else:
        widths = [1.5] * len(edge_weights)

    nx.draw_networkx_nodes(
        graph, pos, nodelist=nodes, node_size=sizes,
        node_color=node_colors, alpha=0.9, ax=ax
    )
    nx.draw_networkx_edges(
        graph, pos, width=widths, alpha=0.45,
        edge_color="gray", ax=ax
    )
    labels = {
        node: f"{node[1]}\n(тема {node[0]})"
        for node in nodes
    }
    nx.draw_networkx_labels(
        graph, pos, labels=labels,
        font_size=8, font_weight="bold", ax=ax
    )

    handles = [
        plt.Line2D(
            [0], [0], marker="o", color="w",
            label=f"Тема {topic}",
            markerfacecolor=topic_colors[topic],
            markersize=9
        )
        for topic in topic_values
    ]
    ax.legend(handles=handles, loc="best", fontsize=8)
    ax.set_title("Ко-встречаемость n-грамм внутри тем")
    ax.axis("off")
    fig.tight_layout()
    return fig


def make_interactive_topic_graph(graph):
    """Интерактивный граф: общие слова показываются при наведении на ребро."""
    if graph.number_of_nodes() == 0:
        return go.Figure().update_layout(title="Нет данных для графа")
    pos = nx.spring_layout(graph, seed=42, k=1.2)
    fig = go.Figure()
    for u, v, data in graph.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        words = ", ".join(data.get("words", []))
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1], mode="lines",
            line=dict(width=1.5 + min(data.get("weight", 1), 5) * 0.5, color="#888"),
            hoverinfo="skip", showlegend=False
        ))
        # Прозрачная точка в середине ребра делает подсказку доступной при наведении.
        fig.add_trace(go.Scatter(
            x=[(x0 + x1) / 2], y=[(y0 + y1) / 2], mode="markers",
            marker=dict(size=14, color="rgba(0,0,0,0.01)"),
            hovertemplate=f"Общие ключевые слова: {words}<extra></extra>",
            showlegend=False
        ))
    nodes = list(graph.nodes())
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes],
        mode="markers+text", text=[f"Тема {n}" for n in nodes],
        textposition="top center", marker=dict(size=28, color="lightcoral", line=dict(width=1, color="#555")),
        hovertext=[f"Тема {n}" for n in nodes], hoverinfo="text", showlegend=False
    ))
    fig.update_layout(title="Связи тем через общие ключевые слова", height=650,
                      margin=dict(l=20, r=20, t=55, b=20),
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      hovermode="closest")
    return fig


def make_interactive_co_graph(graph):
    """Интерактивный граф ко-встречаемости с подсказками по узлам и рёбрам."""
    if graph.number_of_nodes() == 0:
        return go.Figure().update_layout(title="Нет данных для графа")
    pos = nx.spring_layout(graph, seed=42, k=1.5, iterations=80)
    fig = go.Figure()
    for u, v, data in graph.edges(data=True):
        x0, y0 = pos[u]; x1, y1 = pos[v]
        w = data.get("weight", 1)
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines",
            line=dict(width=0.7 + min(w, 10) * 0.25, color="#999"),
            hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=[(x0 + x1) / 2], y=[(y0 + y1) / 2], mode="markers",
            marker=dict(size=14, color="rgba(0,0,0,0.01)"),
            hovertemplate=f"Сила связи (совместных реплик): {w}<extra></extra>",
            showlegend=False))
    nodes = list(graph.nodes())
    topics = sorted({graph.nodes[n].get("topic", n[0]) for n in nodes})
    palette = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3", "#FF6692", "#B6E880", "#FF97FF", "#FECB52"]
    for idx, topic in enumerate(topics):
        group = [n for n in nodes if graph.nodes[n].get("topic", n[0]) == topic]
        freqs = [graph.nodes[n].get("freq", 1) for n in group]
        fig.add_trace(go.Scatter(x=[pos[n][0] for n in group], y=[pos[n][1] for n in group],
            mode="markers+text", text=[n[1] for n in group], textposition="top center",
            marker=dict(size=[12 + min(f, 30) for f in freqs], color=palette[idx % len(palette)]),
            hovertext=[f"Тема {topic}<br>{n[1]}<br>Частота: {graph.nodes[n].get('freq', 0)}" for n in group],
            hoverinfo="text", name=f"Тема {topic}"))
    fig.update_layout(title="Ко-встречаемость n-грамм внутри тем", height=750,
                      margin=dict(l=20, r=20, t=55, b=20),
                      xaxis=dict(visible=False), yaxis=dict(visible=False), hovermode="closest")
    return fig


def fig_to_png_bytes(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=300, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()


# ============================================================
# БОКОВАЯ ПАНЕЛЬ — НАСТРОЙКИ
# ============================================================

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
    range1_label = st.selectbox("Вариант 1", list(range_options), index=0,
        help="Диапазон n-грамм для первого набора ключевых слов и двух графов.")
    range2_label = st.selectbox("Вариант 2", list(range_options), index=4,
        help="Диапазон n-грамм для второго набора ключевых слов и двух графов.")

    min_df = st.number_input(
        "CountVectorizer: min_df",
        min_value=1, max_value=20, value=2, step=1,
        help="Минимальное число документов, в которых должна встретиться n-грамма."
    )
    top_n = st.slider(
        "Количество ключевых n-грамм на тему",
        min_value=5, max_value=30, value=15,
        help="Сколько наиболее значимых ключевых n-грамм показывать для каждой темы и использовать в графах."
    )

    st.divider()
    st.subheader("Стоп-слова")
    default_stop_words = set(russian_stopwords).union(CUSTOM_STOP_LEMMAS)
    default_stop_words.discard("не")
    stop_words_text = st.text_area(
        "Одно слово или выражение на строку",
        value="\n".join(sorted(default_stop_words)),
        height=220,
        help="Слова удаляются при лемматизации до тематического моделирования. Отрицание «не» сохраняется автоматически.",
        key="stop_words_text"
    )

    st.subheader("Постфильтр")
    post_filter_text = st.text_area(
        "Слова и фразы для исключения из ключевых слов и графиков",
        value="\n".join(sorted(DEFAULT_POST_FILTER)),
        height=180,
        help="Исключает указанные слова и фразы из списка ключевых слов и графов; распределение реплик по темам не меняет.",
        key="post_filter_text"
    )

    st.divider()
    st.subheader("Seed-темы")
    seed_text = st.text_area(
        "Одна тема на строку; слова и фразы разделяйте запятыми",
        value=seed_topics_to_text(DEFAULT_SEED_TOPICS),
        height=360,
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


# ============================================================
# ЗАГРУЗКА ФАЙЛОВ
# ============================================================

uploaded_files = st.file_uploader(
    "Загрузите DOCX-транскрипты",
    type=["docx"],
    accept_multiple_files=True
)

st.info(
    "Приложение ищет реплики информанта, начинающиеся с «И:». "
    "Если в ваших транскриптах используется другой маркер, "
    "его нужно будет изменить в функции extract_informant_utterances()."
)

run_analysis = st.button(
    "Запустить тематическое моделирование",
    type="primary",
    use_container_width=True
)


# ============================================================
# ОСНОВНОЙ АНАЛИЗ
# ============================================================

if run_analysis:
    if not uploaded_files:
        st.error("Загрузите хотя бы один DOCX-файл.")
        st.stop()

    valid_orig = []
    doc_sources = []
    file_stats = []

    for uploaded_file in uploaded_files:
        try:
            utterances = extract_informant_utterances(uploaded_file.getvalue())
        except Exception as exc:
            st.warning(f"Не удалось прочитать {uploaded_file.name}: {exc}")
            continue

        utterances = [
            text for text in utterances
            if len(text) >= int(min_utterance_length)
        ]

        valid_orig.extend(utterances)
        doc_sources.extend([uploaded_file.name] * len(utterances))
        file_stats.append({
            "Файл": uploaded_file.name,
            "Реплик информанта": len(utterances)
        })

    if len(valid_orig) < 15:
        st.error(
            f"После извлечения и фильтрации осталось {len(valid_orig)} реплик. "
            "Для запуска требуется не менее 15."
        )
        st.stop()

    STOP_WORDS = parse_lines_to_set(stop_words_text)
    # «не» нельзя удалить из лемматизированного текста
    STOP_WORDS.discard("не")
    POST_FILTER = parse_lines_to_set(post_filter_text)

    seed_topic_list = parse_seed_topics(seed_text, morph)
    if not seed_topic_list:
        st.error("Не удалось прочитать seed-темы. Проверьте формат.")
        st.stop()

    if len(valid_orig) <= n_neighbors:
        st.error(
            f"Число реплик ({len(valid_orig)}) должно быть больше "
            f"UMAP n_neighbors ({n_neighbors}). Уменьшите n_neighbors."
        )
        st.stop()

    # Фиксируем случайность
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    progress = st.progress(0, text="Подготовка анализа...")

    try:
        # ----------------------------------------------------
        # ШАГ 1. ЭМБЕДДИНГИ ПО ОРИГИНАЛЬНЫМ РЕПЛИКАМ
        # ----------------------------------------------------
        progress.progress(10, text="Шаг 1/4. Считаем эмбеддинги исходных реплик...")
        embeddings = embedding_model.encode(
            valid_orig,
            show_progress_bar=False,
            batch_size=32,
            convert_to_numpy=True
        )

        # ----------------------------------------------------
        # ШАГ 2. ЛЕММАТИЗАЦИЯ ПОСЛЕ ЭМБЕДДИНГОВ
        # ----------------------------------------------------
        progress.progress(35, text="Шаг 2/4. Лемматизируем реплики...")
        valid_docs = [
            lemmatize_text(text, morph, STOP_WORDS)
            for text in valid_orig
        ]

        nonempty_indices = [
            i for i, text in enumerate(valid_docs) if text.strip()
        ]
        if len(nonempty_indices) < 15:
            st.error(
                "После лемматизации и удаления стоп-слов осталось "
                "меньше 15 непустых реплик. Измените стоп-слова."
            )
            st.stop()

        valid_orig = [valid_orig[i] for i in nonempty_indices]
        valid_docs = [valid_docs[i] for i in nonempty_indices]
        doc_sources = [doc_sources[i] for i in nonempty_indices]
        embeddings = embeddings[nonempty_indices]

        # ----------------------------------------------------
        # ШАГ 3. GUIDED BERTOPIC
        # ----------------------------------------------------
        progress.progress(50, text="Шаг 3/4. Обучаем Guided BERTopic...")

        vectorizer_guided = CountVectorizer(
            # Фиксированный диапазон для внутреннего представления BERTopic.
            # Пользовательские диапазоны ниже независимо перестраивают
            # ключевые слова и оба графа без повторного обучения кластеров.
            ngram_range=(1, 3),
            min_df=int(min_df),
            max_features=2000,
            token_pattern=r"(?u)\b\w+\b"
        )

        umap_guided = UMAP(
            n_neighbors=int(n_neighbors),
            n_components=5,
            min_dist=0.1,
            metric="cosine",
            random_state=42,
            transform_queue_size=0,
            unique=True
        )

        hdbscan_guided = HDBSCAN(
            min_cluster_size=int(min_cluster_size),
            min_samples=int(min_samples),
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True
        )

        topic_model = BERTopic(
            language="multilingual",
            umap_model=umap_guided,
            hdbscan_model=hdbscan_guided,
            vectorizer_model=vectorizer_guided,
            seed_topic_list=seed_topic_list,
            embedding_model=None,
            calculate_probabilities=False,
            verbose=False
        )

        topics, probabilities = topic_model.fit_transform(
            valid_docs,
            embeddings=embeddings
        )

        topic_info = topic_model.get_topic_info()
        topic_ids = sorted({
            int(topic) for topic in topics if int(topic) != -1
        })

        if not topic_ids:
            st.error(
                "BERTopic не выделил ни одной темы (все реплики попали в шум). "
                "Попробуйте уменьшить min_cluster_size или изменить параметры UMAP."
            )
            st.stop()

        # ----------------------------------------------------
        # ШАГ 4. ТАБЛИЦЫ И КЛЮЧЕВЫЕ СЛОВА
        # ----------------------------------------------------
        progress.progress(75, text="Шаг 4/4. Формируем таблицы и графы...")

        topic_keywords = build_topic_keywords(
            topic_model, topic_ids, POST_FILTER, top_n=top_n
        )

        topic_names = {-1: "Шум / Без темы"}
        topic_rows = []

        topic_info_by_id = {
            int(row["Topic"]): row
            for _, row in topic_info.iterrows()
        }

        for topic_id in topic_ids:
            row = topic_info_by_id.get(topic_id, {})
            items = topic_keywords.get(topic_id, [])
            words = [word for word, _ in items]
            label = " | ".join(words[:8]) if words else f"Тема {topic_id}"
            topic_names[topic_id] = label

            topic_rows.append({
                "ID темы": topic_id,
                "Количество реплик": int(row.get("Count", 0)),
                "Ключевые слова": " | ".join(words),
                "Название темы": label
            })

        df_topics = pd.DataFrame(topic_rows)
        df_results = pd.DataFrame({
            "Файл": doc_sources,
            "ID темы": [int(x) for x in topics],
            "Тема": [topic_names.get(int(x), "Шум / Без темы") for x in topics],
            "Оригинальная реплика": valid_orig,
            "Лемматизированная реплика": valid_docs
        })
        df_stats = pd.DataFrame(file_stats)

        topic_graph, shared_words = make_topic_link_graph(topic_keywords)
        co_graph, co_threshold = make_cooccurrence_graph(
            valid_docs,
            topics,
            topic_keywords,
            POST_FILTER,
            percentile=int(percentile)
        )

        # Метрики качества: силуэт по исходным эмбеддингам и разнообразие ключевых слов.
        labels_for_metric = np.asarray(topics, dtype=int)
        valid_metric_mask = labels_for_metric != -1
        metric_labels = labels_for_metric[valid_metric_mask]
        metric_embeddings = embeddings[valid_metric_mask]
        silhouette = None
        if len(set(metric_labels)) >= 2 and len(metric_labels) > len(set(metric_labels)):
            try:
                silhouette = float(silhouette_score(metric_embeddings, metric_labels, metric="cosine"))
            except Exception:
                silhouette = None
        all_topic_terms = [word for tid in topic_ids for word, _ in topic_keywords.get(tid, [])]
        topic_diversity = (len(set(all_topic_terms)) / len(all_topic_terms)) if all_topic_terms else None

        # Сохраняем в session_state, чтобы вкладки не требовали повторного обучения
        st.session_state["analysis_results"] = {
            "df_topics": df_topics,
            "df_results": df_results,
            "df_stats": df_stats,
            "topic_info": topic_info,
            "topic_graph": topic_graph,
            "shared_words": shared_words,
            "co_graph": co_graph,
            "co_threshold": co_threshold,
            "n_topics": len(topic_ids),
            "n_outliers": int(np.sum(np.asarray(topics) == -1)),
            "n_docs": len(valid_docs),
            "silhouette": silhouette,
            "topic_diversity": topic_diversity,
            "valid_docs": list(valid_docs),
            "valid_orig": list(valid_orig),
            "embeddings": np.asarray(embeddings),
            "topics": np.asarray(topics, dtype=int),
            "doc_sources": list(doc_sources),
            "topic_ids": list(topic_ids),
            "file_stats": list(file_stats),
            "min_df": int(min_df)
        }

        progress.progress(100, text="Анализ завершён.")
        st.success("Тематическое моделирование успешно завершено.")

    except Exception as exc:
        st.error(f"Во время анализа произошла ошибка: {exc}")
        st.exception(exc)
        st.stop()


# ============================================================
# ПЕРЕСТРОЕНИЕ ПРЕДСТАВЛЕНИЙ БЕЗ ПОВТОРНОГО ОБУЧЕНИЯ МОДЕЛИ
# ============================================================

if "analysis_results" in st.session_state:
    results = st.session_state["analysis_results"]
    rebuild = st.button(
        "Перестроить таблицы и оба графа",
        use_container_width=True,
        help="Пересчитывает ключевые слова, таблицы и оба графа по сохранённым темам. SentenceTransformer и BERTopic повторно не запускаются."
    )

    if rebuild or "variant_results" not in st.session_state:
        core_docs = results["valid_docs"]
        core_topics = results["topics"]
        core_topic_ids = results["topic_ids"]
        post_filter_now = parse_lines_to_set(post_filter_text)
        variant_results = {}
        for variant_name, label in [("v1", range1_label), ("v2", range2_label)]:
            ngram_range = range_options[label]
            keywords = build_keywords_for_range(
                core_docs, core_topic_ids, core_topics, post_filter_now,
                top_n=top_n, ngram_range=ngram_range, min_df=results.get("min_df", 1)
            )
            topic_rows = []
            topic_names = {-1: "Шум / Без темы"}
            topic_counts = {int(t): int(np.sum(core_topics == int(t))) for t in core_topic_ids}
            for topic_id in core_topic_ids:
                words = [w for w, _ in keywords.get(int(topic_id), [])]
                label_topic = " | ".join(words[:8]) if words else f"Тема {topic_id}"
                topic_names[int(topic_id)] = label_topic
                topic_rows.append({
                    "ID темы": int(topic_id),
                    "Количество реплик": topic_counts[int(topic_id)],
                    "Ключевые слова": " | ".join(words),
                    "Название темы": label_topic
                })
            df_topics_variant = pd.DataFrame(topic_rows)
            df_replies_variant = pd.DataFrame({
                "Файл": results["doc_sources"],
                "ID темы": [int(x) for x in core_topics],
                "Тема": [topic_names.get(int(x), "Шум / Без темы") for x in core_topics],
                "Оригинальная реплика": results["valid_orig"],
                "Лемматизированная реплика": core_docs
            })
            link_graph, shared = make_topic_link_graph(keywords)
            co_graph_variant, co_threshold_variant = make_cooccurrence_graph(
                core_docs, core_topics, keywords, post_filter_now,
                percentile=int(percentile)
            )
            all_terms = [w for tid in core_topic_ids for w, _ in keywords.get(int(tid), [])]
            diversity = len(set(all_terms)) / len(all_terms) if all_terms else None
            variant_results[variant_name] = {
                "label": label, "ngram_range": ngram_range,
                "keywords": keywords, "df_topics": df_topics_variant,
                "df_replies": df_replies_variant, "topic_graph": link_graph,
                "shared_words": shared, "co_graph": co_graph_variant,
                "co_threshold": co_threshold_variant, "diversity": diversity
            }
        st.session_state["variant_results"] = variant_results
        st.session_state["display_settings"] = {
            "range1": range1_label, "range2": range2_label,
            "top_n": int(top_n), "percentile": int(percentile),
            "post_filter": sorted(post_filter_now)
        }
        st.success("Таблицы и оба графа перестроены. Кластеризация не запускалась повторно.")

    variants = st.session_state.get("variant_results", {})
    settings = st.session_state.get("display_settings", {})
    st.divider()
    st.header("Результаты тематического моделирования")
    c1, c2, c3 = st.columns(3)
    c1.metric("Реплик в анализе", results["n_docs"])
    c2.metric("Выделено тем", results["n_topics"])
    c3.metric("Шумовых реплик", results["n_outliers"])
    if results["n_docs"]:
        st.caption(f"Доля шума: {results['n_outliers'] / results['n_docs'] * 100:.1f}%")

    st.subheader("Метрики качества кластеризации")
    m1, m2 = st.columns(2)
    sil = results.get("silhouette")
    m1.metric("Силуэт (общий для обоих вариантов)", f"{sil:.3f}" if sil is not None else "н/д")
    m1.caption("Рассчитывается по исходным эмбеддингам и неизменным назначениям реплик по темам. Поэтому для двух диапазонов одинаков.")
    if variants:
        m2.metric("Topic diversity — вариант 1", f"{variants['v1']['diversity']:.3f}" if variants['v1']['diversity'] is not None else "н/д")
        st.caption("Разнообразие ключевых слов рассчитывается отдельно для каждого диапазона n-грамм.")

    tabs = st.tabs(["Вариант 1", "Вариант 2", "Экспорт"])
    for idx, key in enumerate(["v1", "v2"]):
        with tabs[idx]:
            if key not in variants:
                st.info("Нажмите «Перестроить таблицы и оба графа».")
                continue
            vr = variants[key]
            st.subheader(f"{key.upper()}: {vr['label']}")
            st.metric("Topic diversity", f"{vr['diversity']:.3f}" if vr['diversity'] is not None else "н/д")
            st.subheader("Таблица тем и ключевых слов")
            st.dataframe(vr["df_topics"], use_container_width=True, hide_index=True)
            st.subheader("Распределение реплик по темам")
            st.dataframe(vr["df_replies"], use_container_width=True, hide_index=True)

            st.subheader("1. Связи тем через общие ключевые слова")
            fig_topic_interactive = make_interactive_topic_graph(vr["topic_graph"])
            st.plotly_chart(fig_topic_interactive, use_container_width=True)
            st.download_button(
                f"Скачать интерактивный граф 1 ({key}, HTML)",
                data=fig_topic_interactive.to_html(include_plotlyjs=True, full_html=True).encode("utf-8"),
                file_name=f"graph_topic_links_{key}.html", mime="text/html", key=f"html_topic_{key}"
            )
            fig_topic_png = draw_topic_graph(vr["topic_graph"], vr["shared_words"])
            st.download_button(
                f"Скачать граф 1 ({key}, PNG)", data=fig_to_png_bytes(fig_topic_png),
                file_name=f"graph_topic_links_{key}.png", mime="image/png", key=f"png_topic_{key}"
            )
            plt.close(fig_topic_png)
            if vr["shared_words"]:
                shared_table = pd.DataFrame([
                    {"Общее ключевое слово": word, "Связанные темы": ", ".join(map(str, tids)), "Количество тем": len(tids)}
                    for word, tids in sorted(vr["shared_words"].items(), key=lambda item: len(item[1]), reverse=True)
                ])
                st.dataframe(shared_table, use_container_width=True, hide_index=True)

            st.divider()
            st.subheader("2. Граф ко-встречаемости n-грамм")
            st.caption("Размер узла отражает частоту n-граммы; сила связи на ребре — число реплик, в которых две n-граммы встретились вместе.")
            if vr["co_threshold"] is not None:
                st.caption(f"Порог фильтрации: {vr['co_threshold']:.2f} (перцентиль {settings.get('percentile', percentile)}).")
            fig_co_interactive = make_interactive_co_graph(vr["co_graph"])
            st.plotly_chart(fig_co_interactive, use_container_width=True)
            st.download_button(
                f"Скачать интерактивный граф 2 ({key}, HTML)",
                data=fig_co_interactive.to_html(include_plotlyjs=True, full_html=True).encode("utf-8"),
                file_name=f"graph_cooccurrence_{key}.html", mime="text/html", key=f"html_co_{key}"
            )
            fig_co_png = draw_cooccurrence_graph(vr["co_graph"])
            st.download_button(
                f"Скачать граф 2 ({key}, PNG)", data=fig_to_png_bytes(fig_co_png),
                file_name=f"graph_cooccurrence_{key}.png", mime="image/png", key=f"png_co_{key}"
            )
            plt.close(fig_co_png)
            co_graph = vr["co_graph"]
            st.caption(f"Узлов: {co_graph.number_of_nodes()} · Рёбер: {co_graph.number_of_edges()}")
            if co_graph.number_of_edges():
                edge_df = pd.DataFrame([
                    {"Тема": u[0], "N-грамма 1": u[1], "N-грамма 2": v[1], "Сила связи (совместных реплик)": data["weight"]}
                    for u, v, data in co_graph.edges(data=True)
                ]).sort_values("Сила связи (совместных реплик)", ascending=False)
                st.dataframe(edge_df, use_container_width=True, hide_index=True)
            else:
                st.info("После фильтрации не осталось рёбер. Уменьшите перцентиль и перестройте графы.")

    with tabs[2]:
        st.subheader("Экспорт таблиц")
        if variants:
            excel_buffer = BytesIO()
            with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                results["df_stats"].to_excel(writer, sheet_name="Статистика файлов", index=False)
                for key in ["v1", "v2"]:
                    vr = variants[key]
                    vr["df_topics"].to_excel(writer, sheet_name=f"Темы_{key}", index=False)
                    vr["df_replies"].to_excel(writer, sheet_name=f"Реплики_{key}", index=False)
                    pd.DataFrame([
                        {"Ключевое слово": w, "Темы": ", ".join(map(str, tids))}
                        for w, tids in vr["shared_words"].items()
                    ]).to_excel(writer, sheet_name=f"Связи_{key}", index=False)
                    pd.DataFrame([
                        {"ID темы": u[0], "N-грамма 1": u[1], "N-грамма 2": v[1], "Вес": d["weight"]}
                        for u, v, d in vr["co_graph"].edges(data=True)
                    ]).to_excel(writer, sheet_name=f"Ко-встреч_{key}", index=False)
            st.download_button(
                "Скачать результаты обоих вариантов в Excel",
                data=excel_buffer.getvalue(), file_name="bertopic_two_ngram_variants.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )
        st.caption("Силуэт и распределение реплик общие для обоих вариантов: они основаны на одной кластеризации BERTopic.")
else:
    st.info(
        "Загрузите DOCX-файлы, при необходимости измените настройки "
        "в боковой панели и нажмите «Запустить тематическое моделирование»."
    )

st.divider()
st.caption(
    "Обработка выполняется в той среде, где запущено приложение: "
    "на вашем компьютере при локальном запуске или на облачном сервере "
    "при использовании онлайн-версии. При первом запуске SentenceTransformer "
    "скачивает модель в кэш; потребуется подключение к интернету. "
    "Удалите личные и конфиденциальные данные перед публикацией в онлайн-демоверсию."
)
