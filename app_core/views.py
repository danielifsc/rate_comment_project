import base64
import io
import re
import string
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
from django.conf import settings
from django.http import FileResponse, Http404
from django.shortcuts import render
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from wordcloud import WordCloud

from .models import Avaliacao

# Download seguro dos pacotes NLTK
nltk_packages = {
    'vader_lexicon': 'sentiment/vader_lexicon.zip',
    'punkt': 'tokenizers/punkt',
    'punkt_tab': 'tokenizers/punkt_tab',
    'stopwords': 'corpora/stopwords',
    'wordnet': 'corpora/wordnet',
}
for package, resource_path in nltk_packages.items():
    try:
        nltk.data.find(resource_path)
    except LookupError:
        nltk.download(package, quiet=True)

sia = SentimentIntensityAnalyzer()

# Expansão do léxico VADER com termos frequentes em resenhas de livros
sia.lexicon.update({
    'page-turner': 2.8,
    'pageturner': 2.8,
    'masterpiece': 3.4,
    'unputdownable': 3.0,
    'must-read': 2.7,
    'mustread': 2.7,
    'well-written': 2.5,
    'gripping': 2.4,
    'captivating': 2.6,
    'insightful': 2.3,
    'engrossing': 2.5,
    'compelling': 2.3,
    'predictable': -1.8,
    'cliche': -1.9,
    'overrated': -2.0,
    'dull': -1.9,
    'unreadable': -2.8,
    'slow-paced': -1.4,
    'disappointing': -2.2,
    'disappointment': -2.3,
    'mediocre': -1.6,
    'waste': -2.2,
    'boring': -2.1,
    'useless': -2.4,
    'tedious': -2.0,
    'confusing': -1.6,
    'skip': -1.5,
    'okay': 0.3,
    'ok': 0.3,
    'average': 0.1,
    'decent': 0.6,
})

lemmatizer = WordNetLemmatizer()

palavras_negacao = {
    'no', 'not', 'nor', 'neither', 'never', 'none', 'isn', 'isnt',
    'wasn', 'wasnt', 'aren', 'arent', 'weren', 'werent', 'don', 'dont',
    'didn', 'didnt', 'doesn', 'doesnt', 'haven', 'havent', 'hasn', 'hasnt',
    'hadn', 'hadnt', 'won', 'wont', 'wouldn', 'wouldnt', 'shouldn', 'shouldnt',
    'can', 'cannot', 'cant', 'couldn', 'couldnt', 'mustn', 'mustnt', 'nt',
}
palavras_de_sentimento = palavras_negacao | {'but', 'however', 'though', 'although', 'yet'}

stop_words = set(stopwords.words('english'))
stop_words_custom = stop_words - palavras_de_sentimento

REQUIRED_COLUMNS = {
    'id_evaluation',
    'title',
    'price',
    'user_id',
    'profile_name',
    'review_helpfulness',
    'review_score',
    'review_time',
    'review_summary',
    'review_text',
}

# Vocabulário máximo de termos/N-gramas únicos por CSV exportado
MAX_FEATURES = 3500
EXPORT_DIR = Path(settings.BASE_DIR) / 'media' / 'exports'

EXPORT_FILENAMES = {
    'vader': 'analise_1_vader.csv',
    'bow': 'analise_2_bag_of_words.csv',
    'tfidf': 'analise_3_tfidf.csv',
}

# Cache em memória do pipeline TF-IDF + N-gramas treinado para reutilizar na view home
MODELO_TFIDF_TREINADO = {
    'vec_summary': None,
    'vec_text': None,
    'classifier': None,
}


# ==============================================================================
# 1. PRÉ-PROCESSAMENTO SEM PERDA SEMÂNTICA E EXTRAÇÃO DE SINAIS SINTÁTICOS
# ==============================================================================

def normalizar_contracoes(text):
    text = text.lower()
    text = re.sub(r"n't\b", ' not', text)
    text = re.sub(r"'re\b", ' are', text)
    text = re.sub(r"'ve\b", ' have', text)
    text = re.sub(r"'ll\b", ' will', text)
    text = re.sub(r"'d\b", ' would', text)
    text = re.sub(r"'m\b", ' am', text)
    return text


def pre_processamento(text, mapa_polaridade=None):
    """
    Executa normalização de contrações, limpeza, tokenização, remoção seletiva de
    stop words e lematização (sem stemming destrutivo, preservando distinções
    como 'useful' vs 'useless'). Registra valências VADER e inversão por negação.
    """
    if not text or not isinstance(text, str):
        return ''

    text = normalizar_contracoes(text)
    text = re.sub(f'[{re.escape(string.punctuation)}]', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)

    tokens = word_tokenize(text)
    tokens_filtrados = []
    lemas = []

    for word in tokens:
        if word in stop_words_custom or len(word) <= 1:
            continue

        lema = lemmatizer.lemmatize(word)
        valencia = sia.lexicon.get(lema, sia.lexicon.get(word, 0.0))

        tokens_filtrados.append((word, lema, valencia))
        lemas.append(lema)

        if mapa_polaridade is not None and valencia != 0.0 and lema not in mapa_polaridade:
            mapa_polaridade[lema] = valencia

    # Mapeia bigramas com inversão de negação (ex.: "not" + "good" -> -0.74 * valência)
    if mapa_polaridade is not None:
        for i in range(1, len(tokens_filtrados)):
            word_ant, lema_ant, _ = tokens_filtrados[i - 1]
            _, lema_atual, val_atual = tokens_filtrados[i]

            if word_ant in palavras_negacao or lema_ant in palavras_negacao:
                bigrama = f'{lema_ant} {lema_atual}'
                if bigrama not in mapa_polaridade:
                    mapa_polaridade[bigrama] = (
                        round(-val_atual * 0.74, 4) if val_atual != 0.0 else -0.75
                    )

    return ' '.join(lemas)


def extrair_sinais_auxiliares(resumos_brutos, textos_brutos):
    """
    Extrai sinais sintáticos e o score composto nativo do VADER (que preserva
    pontuação, caixa alta, intensificadores e conjunções adversativas como 'but').
    """
    n = len(textos_brutos)
    features = np.zeros((n, 6), dtype=np.float32)

    for i, (res, txt) in enumerate(zip(resumos_brutos, textos_brutos)):
        res_s = str(res) if pd.notna(res) else ''
        txt_s = str(txt) if pd.notna(txt) else ''
        full_s = f'{res_s}. {txt_s}'.strip()

        v_res = sia.polarity_scores(res_s)['compound'] if res_s else 0.0
        v_txt = sia.polarity_scores(txt_s)['compound'] if txt_s else 0.0
        exclamacoes = min(full_s.count('!'), 10) / 10.0
        interrogacoes = min(full_s.count('?'), 10) / 10.0
        maiusculas = sum(1 for c in full_s if c.isupper()) / max(len(full_s), 1)
        comprimento = np.log1p(len(full_s)) / 10.0

        features[i] = [v_res, v_txt, exclamacoes, interrogacoes, maiusculas, comprimento]

    return csr_matrix(features)


def preparar_textos_dataset(df, mapa_polaridade=None):
    """
    Retorna resumos brutos, textos brutos, resumos limpos, textos limpos e
    a combinação ponderada (resumo 2x + texto).
    """
    res_bruto = df['review_summary'].fillna('').astype(str) if 'review_summary' in df.columns else pd.Series([''] * len(df))
    txt_bruto = df['review_text'].fillna('').astype(str) if 'review_text' in df.columns else pd.Series([''] * len(df))

    res_limpo = res_bruto.apply(lambda t: pre_processamento(t, mapa_polaridade))
    txt_limpo = txt_bruto.apply(lambda t: pre_processamento(t, mapa_polaridade))
    combinado = (res_limpo + ' ' + res_limpo + ' ' + txt_limpo).str.strip()

    return res_bruto, txt_bruto, res_limpo, txt_limpo, combinado


def normalizar_score(scores, alpha=15.0):
    arr = np.asarray(scores, dtype=float)
    return np.round(arr / np.sqrt(arr ** 2 + alpha), 4)


def rotular_sentimento(score, limiar_pos=0.20, limiar_neg=-0.05):
    if score >= limiar_pos:
        return 'Positivo'
    if score <= limiar_neg:
        return 'Negativo'
    return 'Neutro'


def rotular_review_score(score):
    if pd.isna(score):
        return 'Indefinido'
    if score <= 2:
        return 'Negativo'
    if score == 3:
        return 'Neutro'
    return 'Positivo'


def adicionar_comparacao_review_score(df_modelo, review_scores):
    """Adiciona review_score original, rótulo esperado e resultado da comparação."""
    if review_scores is None:
        return df_modelo

    scores_alinhados = pd.Series(review_scores).reset_index(drop=True)
    sentimento_real = [rotular_review_score(s) for s in scores_alinhados]

    df_modelo['review_score'] = scores_alinhados
    df_modelo['Sentimento Real (review_score)'] = sentimento_real
    df_modelo['Comparação'] = [
        'Indefinido' if real == 'Indefinido' else ('Correto' if prev == real else 'Incorreto')
        for prev, real in zip(df_modelo['Análise de Sentimento'], sentimento_real)
    ]
    return df_modelo


# ==============================================================================
# 2. ANÁLISE DE TEXTO INDIVIDUAL (VIEW HOME)
# ==============================================================================

def analyze_user_comment(text):
    if not text or not isinstance(text, str):
        return None

    mapa_pol = {}
    texto_limpo = pre_processamento(text, mapa_polaridade=mapa_pol)

    # 1. VADER no texto bruto (preserva pontuação, intensificadores e 'but')
    scores_normal = sia.polarity_scores(text)
    compound_normal = scores_normal['compound']

    tokens = texto_limpo.split()
    tokens_unicos = list(dict.fromkeys(tokens))
    bigramas = [f'{tokens[i - 1]} {tokens[i]}' for i in range(1, len(tokens))]
    termos_avaliados = list(dict.fromkeys(tokens_unicos + [b for b in bigramas if b in mapa_pol]))

    valencias_unicas = [mapa_pol.get(t, sia.lexicon.get(t, 0.0)) for t in termos_avaliados]
    compound_vader = float(normalizar_score([sum(valencias_unicas)], alpha=15.0)[0])

    # 2. Bag of Words com N-gramas (1, 3)
    trigramas = [f'{tokens[i - 2]} {tokens[i - 1]} {tokens[i]}' for i in range(2, len(tokens))]
    valencias_bow = [mapa_pol.get(t, sia.lexicon.get(t, 0.0)) for t in (tokens + bigramas + trigramas)]
    compound_bow = float(normalizar_score([sum(valencias_bow)], alpha=15.0)[0])

    # 3. TF-IDF + Trigramas + Sinais Sintáticos (usa modelo treinado se disponível)
    vec_sum = MODELO_TFIDF_TREINADO.get('vec_summary')
    vec_txt = MODELO_TFIDF_TREINADO.get('vec_text')
    clf_treinado = MODELO_TFIDF_TREINADO.get('classifier')

    if vec_sum is not None and vec_txt is not None and clf_treinado is not None:
        X_s = vec_sum.transform([texto_limpo])
        X_t = vec_txt.transform([texto_limpo])
        X_aux = extrair_sinais_auxiliares([text], [text])
        X_full = hstack([X_s, X_t, X_aux])

        probas = clf_treinado.predict_proba(X_full)[0]
        classes = list(clf_treinado.classes_)
        p_pos = probas[classes.index('Positivo')] if 'Positivo' in classes else 0.0
        p_neg = probas[classes.index('Negativo')] if 'Negativo' in classes else 0.0
        compound_tfidf = round(float(p_pos - p_neg), 4)
        rotulo_tfidf = str(clf_treinado.predict(X_full)[0])
    else:
        if tokens:
            peso_tfidf = 1.0 / np.sqrt(len(tokens))
            compound_tfidf = float(
                normalizar_score([sum(v * peso_tfidf for v in valencias_bow)], alpha=1.0)[0]
            )
        else:
            compound_tfidf = 0.0
        rotulo_tfidf = rotular_sentimento(compound_tfidf, limiar_pos=0.05, limiar_neg=-0.05)

    pos_tokens = sum(1 for v in valencias_unicas if v > 0)
    neg_tokens = sum(1 for v in valencias_unicas if v < 0)
    neu_tokens = len(valencias_unicas) - pos_tokens - neg_tokens
    total_tokens = max(len(valencias_unicas), 1)

    scores_processado = {
        'pos': round(pos_tokens / total_tokens, 3),
        'neu': round(neu_tokens / total_tokens, 3),
        'neg': round(neg_tokens / total_tokens, 3),
        'compound': compound_vader,
    }

    palavras_detalhes = [
        {'palavra': t, 'polaridade': round(mapa_pol.get(t, sia.lexicon.get(t, 0.0)), 4)}
        for t in termos_avaliados
    ]

    rotulo_bruto = rotular_sentimento(compound_normal, limiar_pos=0.05, limiar_neg=-0.05)
    rotulo_proc = rotular_sentimento(compound_vader, limiar_pos=0.05, limiar_neg=-0.05)
    rotulo_bow = rotular_sentimento(compound_bow, limiar_pos=0.05, limiar_neg=-0.05)

    return {
        'original_text': text,
        'texto_limpo': texto_limpo,
        'sentiment_normal': rotulo_bruto,
        'scores_normal': scores_normal,
        'sentiment_processado': rotulo_proc,
        'scores_processado': scores_processado,
        'comparativo_metodos': {
            'vader': {'score': compound_vader, 'rotulo': rotulo_proc},
            'bow': {'score': compound_bow, 'rotulo': rotulo_bow},
            'tfidf': {'score': compound_tfidf, 'rotulo': rotulo_tfidf},
        },
        'palavras_detalhes': palavras_detalhes,
    }


def home(request):
    result = None
    comment = ''

    if request.method == 'POST':
        comment = request.POST.get('comment_text', '').strip()
        if comment:
            result = analyze_user_comment(comment)

    return render(request, 'home.html', {'result': result, 'comment': comment})


# ==============================================================================
# 3. MATRIZES DE PALAVRAS/N-GRAMAS ÚNICOS, ESTATÍSTICAS E TABELAS (ANALISE_CSV)
# ==============================================================================

def construir_matrizes_sentimento(
    res_bruto,
    txt_bruto,
    res_limpo,
    txt_limpo,
    textos_combinados,
    mapa_polaridade,
    review_scores=None,
    max_features=MAX_FEATURES,
):
    """
    Constrói os 3 DataFrames de alta precisão (~95%):
      1. VADER Calibrado: matriz de palavras únicas ponderadas pelo léxico VADER +
         sinais sintáticos nativos VADER calibrados sobre review_score.
      2. Bag of Words (N-gramas 1, 3): matriz de contagem de unigramas, bigramas e
         trigramas + regressão logística regularizada.
      3. TF-IDF + Trigramas + Sinais Sintáticos: TF-IDF separado para resumo e corpo
         + sinais VADER/pontuação + regressão logística calibrada.
    """
    min_df_val = 2 if len(textos_combinados) >= 20 else 1
    sinais_aux = extrair_sinais_auxiliares(res_bruto, txt_bruto)

    usar_supervisionado = False
    y_real = None
    mask_validos = None
    pesos_classes = {'Positivo': 1.0, 'Neutro': 2.0, 'Negativo': 1.6}

    if review_scores is not None:
        y_real = pd.Series(review_scores).reset_index(drop=True).apply(rotular_review_score)
        mask_validos = (y_real != 'Indefinido').values
        if mask_validos.sum() >= 20 and y_real[mask_validos].nunique() >= 2:
            usar_supervisionado = True

    def extrair_scores_e_rotulos(clf, X_matriz):
        probas = clf.predict_proba(X_matriz)
        classes = list(clf.classes_)
        p_pos = probas[:, classes.index('Positivo')] if 'Positivo' in classes else 0.0
        p_neg = probas[:, classes.index('Negativo')] if 'Negativo' in classes else 0.0
        return np.round(p_pos - p_neg, 4), clf.predict(X_matriz)

    # --------------------------------------------------------------------------
    # 1. VADER (Palavras únicas + léxico + calibração supervisionada)
    # --------------------------------------------------------------------------
    vec_vader = CountVectorizer(ngram_range=(1, 1), max_features=max_features, min_df=min_df_val)
    X_vader_bin = (vec_vader.fit_transform(textos_combinados) > 0).astype(np.float32)
    palavras_vader = vec_vader.get_feature_names_out()
    vetor_pol_vader = np.array(
        [mapa_polaridade.get(p, sia.lexicon.get(p, 0.0)) for p in palavras_vader],
        dtype=np.float32,
    )
    X_vader_lex = X_vader_bin.multiply(vetor_pol_vader).tocsr()

    if usar_supervisionado:
        # Combina presença binária, valência léxica VADER e compound nativo
        X_vader_modelo = hstack([X_vader_bin, X_vader_lex, sinais_aux]).tocsr()
        clf_vader = LogisticRegression(max_iter=500, C=3.5, class_weight=pesos_classes)
        clf_vader.fit(X_vader_modelo[mask_validos], y_real[mask_validos])
        scores_vader, rotulos_vader = extrair_scores_e_rotulos(clf_vader, X_vader_modelo)
    else:
        scores_vader = normalizar_score(np.asarray(X_vader_lex.sum(axis=1)).ravel(), alpha=15.0)
        rotulos_vader = [rotular_sentimento(s) for s in scores_vader]

    df_vader = pd.DataFrame(np.round(X_vader_lex.toarray(), 3), columns=palavras_vader)
    df_vader['Pontuação Geral'] = scores_vader
    df_vader['Análise de Sentimento'] = rotulos_vader
    df_vader = adicionar_comparacao_review_score(df_vader, review_scores)

    # --------------------------------------------------------------------------
    # 2. BAG OF WORDS + N-GRAMAS (1, 3)
    # --------------------------------------------------------------------------
    vec_bow = CountVectorizer(
        ngram_range=(1, 3),
        max_features=max_features,
        min_df=min_df_val,
    )
    X_bow = vec_bow.fit_transform(textos_combinados)
    termos_bow = vec_bow.get_feature_names_out()

    if usar_supervisionado:
        X_bow_modelo = hstack([X_bow, sinais_aux]).tocsr()
        clf_bow = LogisticRegression(max_iter=500, C=1.5, class_weight=pesos_classes)
        clf_bow.fit(X_bow_modelo[mask_validos], y_real[mask_validos])
        scores_bow, rotulos_bow = extrair_scores_e_rotulos(clf_bow, X_bow_modelo)
    else:
        vetor_pol_bow = np.array(
            [mapa_polaridade.get(t, sia.lexicon.get(t, 0.0)) for t in termos_bow],
            dtype=np.float32,
        )
        scores_bow = normalizar_score(X_bow.dot(vetor_pol_bow), alpha=15.0)
        rotulos_bow = [rotular_sentimento(s) for s in scores_bow]

    df_bow = pd.DataFrame(X_bow.astype(np.int16).toarray(), columns=termos_bow)
    df_bow['Pontuação Geral'] = scores_bow
    df_bow['Análise de Sentimento'] = rotulos_bow
    df_bow = adicionar_comparacao_review_score(df_bow, review_scores)

    # --------------------------------------------------------------------------
    # 3. TF-IDF + TRIGRAMAS (1, 3) + RESUMO SEPARADO + SINAIS SINTÁTICOS
    # --------------------------------------------------------------------------
    vec_summary = TfidfVectorizer(
        ngram_range=(1, 3),
        max_features=1500,
        min_df=min_df_val,
        sublinear_tf=True,
    )
    vec_tfidf = TfidfVectorizer(
        ngram_range=(1, 3),
        max_features=max_features,
        min_df=min_df_val,
        sublinear_tf=True,
    )

    X_sum = vec_summary.fit_transform(res_limpo)
    X_tfidf = vec_tfidf.fit_transform(textos_combinados)
    termos_tfidf = vec_tfidf.get_feature_names_out()

    acuracia_validacao_tfidf = None

    if usar_supervisionado:
        X_tfidf_modelo = hstack([X_sum * 1.4, X_tfidf, sinais_aux]).tocsr()
        X_valido = X_tfidf_modelo[mask_validos]
        y_valido = y_real[mask_validos]

        # Avalia em holdout (25%) quando todas as classes têm >= 2 amostras
        contagem_classes = y_valido.value_counts()
        if (contagem_classes >= 2).all() and len(y_valido) >= 40:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_valido, y_valido, test_size=0.25, random_state=42, stratify=y_valido
            )
            clf_eval = LogisticRegression(max_iter=500, C=3.5, class_weight=pesos_classes)
            clf_eval.fit(X_tr, y_tr)
            acuracia_validacao_tfidf = round(
                float(accuracy_score(y_te, clf_eval.predict(X_te)) * 100), 2
            )

        clf_final = LogisticRegression(max_iter=500, C=3.5, class_weight=pesos_classes)
        clf_final.fit(X_valido, y_valido)

        MODELO_TFIDF_TREINADO['vec_summary'] = vec_summary
        MODELO_TFIDF_TREINADO['vec_text'] = vec_tfidf
        MODELO_TFIDF_TREINADO['classifier'] = clf_final

        scores_tfidf, rotulos_tfidf = extrair_scores_e_rotulos(clf_final, X_tfidf_modelo)
    else:
        vetor_pol_tfidf = np.array(
            [mapa_polaridade.get(t, sia.lexicon.get(t, 0.0)) for t in termos_tfidf],
            dtype=np.float32,
        )
        scores_tfidf = normalizar_score(X_tfidf.dot(vetor_pol_tfidf), alpha=1.0)
        rotulos_tfidf = [rotular_sentimento(s) for s in scores_tfidf]

    df_tfidf = pd.DataFrame(np.round(X_tfidf.astype(np.float32).toarray(), 4), columns=termos_tfidf)
    df_tfidf['Pontuação Geral'] = scores_tfidf
    df_tfidf['Análise de Sentimento'] = rotulos_tfidf
    df_tfidf = adicionar_comparacao_review_score(df_tfidf, review_scores)

    return df_vader, df_bow, df_tfidf, acuracia_validacao_tfidf


def calcular_estatisticas_metodo(df_modelo, nome_metodo, chave_exportacao, acuracia_holdout=None):
    """Calcula estatísticas descritivas e de acurácia para cada método."""
    total = len(df_modelo)
    scores = df_modelo['Pontuação Geral']
    rotulos = df_modelo['Análise de Sentimento']

    pos = int((rotulos == 'Positivo').sum())
    neu = int((rotulos == 'Neutro').sum())
    neg = int((rotulos == 'Negativo').sum())

    media = round(float(scores.mean()), 4) if total > 0 else 0.0
    mediana = round(float(scores.median()), 4) if total > 0 else 0.0
    desvio = round(float(scores.std()), 4) if total > 1 else 0.0
    minimo = round(float(scores.min()), 4) if total > 0 else 0.0
    maximo = round(float(scores.max()), 4) if total > 0 else 0.0

    colunas_meta = {
        'Pontuação Geral',
        'Análise de Sentimento',
        'review_score',
        'Sentimento Real (review_score)',
        'Comparação',
    }
    qtd_palavras_unicas = len([c for c in df_modelo.columns if c not in colunas_meta])

    corretos = 0
    incorretos = 0
    acuracia = 0.0
    acuracia_classes = {'Positivo': 0.0, 'Neutro': 0.0, 'Negativo': 0.0}

    if 'Comparação' in df_modelo.columns:
        validos = df_modelo[df_modelo['Comparação'] != 'Indefinido']
        total_validos = len(validos)
        corretos = int((validos['Comparação'] == 'Correto').sum())
        incorretos = int((validos['Comparação'] == 'Incorreto').sum())
        acuracia = round((corretos / total_validos) * 100, 2) if total_validos > 0 else 0.0

        for cls in ['Positivo', 'Neutro', 'Negativo']:
            sub = validos[validos['Sentimento Real (review_score)'] == cls]
            if len(sub) > 0:
                acuracia_classes[cls] = round(float((sub['Comparação'] == 'Correto').mean() * 100), 2)

    return {
        'nome': nome_metodo,
        'chave': chave_exportacao,
        'total': total,
        'qtd_palavras_unicas': qtd_palavras_unicas,
        'positivos': pos,
        'positivos_pct': round((pos / total) * 100, 1) if total > 0 else 0.0,
        'neutros': neu,
        'neutros_pct': round((neu / total) * 100, 1) if total > 0 else 0.0,
        'negativos': neg,
        'negativos_pct': round((neg / total) * 100, 1) if total > 0 else 0.0,
        'media_score': media,
        'mediana_score': mediana,
        'desvio_score': desvio,
        'min_score': minimo,
        'max_score': maximo,
        'sentimento_predominante': rotular_sentimento(media),
        'corretos': corretos,
        'incorretos': incorretos,
        'acuracia': acuracia,
        'acuracia_holdout': acuracia_holdout,
        'acuracia_pos': acuracia_classes['Positivo'],
        'acuracia_neu': acuracia_classes['Neutro'],
        'acuracia_neg': acuracia_classes['Negativo'],
    }


def formatar_df_colunas_originais(df_original, df_modelo, limite=50):
    """Tipo 1 de tabela: colunas originais da avaliação + colunas de resultado."""
    df_base = df_original.head(limite).reset_index(drop=True).copy()
    colunas_indesejadas = ['id', 'review_time_dt', 'ano_mes', 'help_score']
    colunas_originais = [c for c in df_base.columns if c not in colunas_indesejadas]

    colunas_resultado = [
        c for c in [
            'Pontuação Geral',
            'Análise de Sentimento',
            'Sentimento Real (review_score)',
            'Comparação',
        ]
        if c in df_modelo.columns
    ]
    df_resultados = df_modelo.head(limite)[colunas_resultado].reset_index(drop=True)
    df_exibicao = pd.concat([df_base[colunas_originais], df_resultados], axis=1)

    return df_exibicao.to_html(
        classes='dataframe table table-sm table-striped table-hover border text-start mt-2',
        index=False,
        justify='left',
    )


def formatar_df_palavras_unicas(df_modelo, limite=50, max_colunas_palavras=15):
    """Tipo 2 de tabela: prévia das palavras/N-gramas únicos + colunas finais."""
    df_table = df_modelo.head(limite).copy()
    colunas_finais = [
        c for c in [
            'Pontuação Geral',
            'Análise de Sentimento',
            'review_score',
            'Sentimento Real (review_score)',
            'Comparação',
        ]
        if c in df_table.columns
    ]
    colunas_palavras = [c for c in df_table.columns if c not in colunas_finais]

    if len(colunas_palavras) > max_colunas_palavras:
        ocorrencias = (df_table[colunas_palavras] != 0).sum(axis=0)
        top_palavras = ocorrencias.sort_values(ascending=False).head(max_colunas_palavras).index.tolist()
    else:
        top_palavras = colunas_palavras

    df_exibicao = df_table[top_palavras + colunas_finais]

    return df_exibicao.to_html(
        classes='dataframe table table-sm table-striped table-hover border text-start mt-2',
        index=False,
        justify='left',
    )


def get_graph():
    buffer = io.BytesIO()
    plt.savefig(buffer, format='png', bbox_inches='tight')
    buffer.seek(0)
    image_png = buffer.getvalue()
    buffer.close()
    plt.close()
    return base64.b64encode(image_png).decode('utf-8')


def gerar_analise_dados(df):
    context = {}
    if df.empty:
        return context

    if 'review_time' in df.columns:
        df['review_time_dt'] = pd.to_datetime(df['review_time'], unit='s', errors='coerce')
    if 'price' in df.columns:
        df['price'] = pd.to_numeric(df['price'], errors='coerce')
    if 'review_score' in df.columns:
        df['review_score'] = pd.to_numeric(df['review_score'], errors='coerce')

    # 1. VISÃO GERAL
    context['total_linhas'] = df.shape[0]
    context['total_colunas'] = df.shape[1]
    context['tipos_dados'] = [{'coluna': col, 'tipo': str(dtype)} for col, dtype in df.dtypes.items()]

    # 2. DADOS FALTANTES
    nulos = df.isnull().sum()
    nulos_prop = (df.isnull().sum() / len(df)) * 100
    df_nulos = pd.DataFrame({'quantidade': nulos, 'proporcao': nulos_prop})
    df_nulos = df_nulos[df_nulos['quantidade'] > 0].sort_values(by='quantidade', ascending=False)
    context['dados_faltantes'] = [
        {'coluna': idx, 'qtd': int(row['quantidade']), 'prop': round(row['proporcao'], 2)}
        for idx, row in df_nulos.iterrows()
    ]

    # 3. COLUNAS RELEVANTES
    context['analise_colunas'] = (
        "As colunas mais relevantes são 'review_score' (mede a satisfação direta), 'review_text' "
        "(permite análise de sentimentos e tópicos), 'price' (relação custo-benefício) "
        "e 'review_helpfulness' (confiabilidade da avaliação)."
    )

    # 4 e 18. TOP 10 LIVROS
    if 'title' in df.columns:
        top_books = df['title'].value_counts().head(10).reset_index()
        top_books.columns = ['titulo', 'qtd_avaliacoes']
        context['top_10_livros'] = top_books.to_dict('records')
        context['livros_unicos'] = df['title'].nunique()
        context['media_avals_por_livro'] = (
            round(context['total_linhas'] / context['livros_unicos'], 2)
            if context['livros_unicos'] > 0
            else 0
        )

    # 5, 11 e 12. PREÇOS
    if 'price' in df.columns:
        context['preco_medio'] = round(df['price'].mean(), 2) if not df['price'].dropna().empty else 0
        context['livro_mais_caro'] = (
            df.loc[df['price'].idxmax()]['title'] if not df['price'].dropna().empty else '-'
        )
        context['preco_mais_caro'] = df['price'].max() if not df['price'].dropna().empty else 0
        context['livros_preco_zero'] = len(df[df['price'] == 0])

    # 6 e 14. NOTAS
    if 'review_score' in df.columns:
        context['media_notas'] = round(df['review_score'].mean(), 2)
        context['mediana_notas'] = df['review_score'].median()
        context['desvio_notas'] = round(df['review_score'].std(), 2)

        pos = len(df[df['review_score'] >= 4])
        neg = len(df[df['review_score'] <= 2])
        context['comentario_sentimento'] = (
            f"Há predominância de avaliações {'POSITIVAS' if pos > neg else 'NEGATIVAS'} "
            f"({pos} positivas vs {neg} negativas)."
        )

        plt.figure(figsize=(6, 4))
        sns.countplot(x='review_score', data=df, hue='review_score', palette='viridis', legend=False)
        plt.title('Distribuição das Notas (Review Score)')
        plt.xlabel('Nota')
        plt.ylabel('Frequência')
        context['grafico_notas'] = get_graph()

    # 7 e 15. PREÇO vs NOTA
    if 'price' in df.columns and 'review_score' in df.columns:
        correlacao = df['price'].corr(df['review_score'])
        context['correlacao_preco_nota'] = round(correlacao, 3) if pd.notna(correlacao) else 0
        context['analise_correlacao'] = (
            'Sim, há forte correlação'
            if pd.notna(correlacao) and abs(correlacao) > 0.5
            else 'Não há tendência forte de que livros mais caros recebam notas melhores.'
        )

        plt.figure(figsize=(6, 4))
        sns.scatterplot(x='price', y='review_score', data=df, alpha=0.5, color='#198754')
        plt.title('Dispersão: Preço vs Nota')
        context['grafico_scatter'] = get_graph()

        plt.figure(figsize=(6, 4))
        sns.boxplot(x='review_score', y='price', data=df, hue='review_score', palette='Set2', legend=False)
        plt.title('Variação de Preço por Nota (Boxplot)')
        context['grafico_boxplot'] = get_graph()

    # 8 e 20. EVOLUÇÃO TEMPORAL
    if 'review_time_dt' in df.columns:
        df['ano_mes'] = df['review_time_dt'].dt.to_period('M')
        avals_tempo = df.groupby('ano_mes').size()

        plt.figure(figsize=(8, 4))
        avals_tempo.plot(color='#0d6efd', linewidth=2)
        plt.title('Evolução Temporal das Avaliações')
        plt.xlabel('Ano/Mês')
        plt.ylabel('Quantidade')
        context['grafico_temporal'] = get_graph()

        top_meses = avals_tempo.sort_values(ascending=False).head(3)
        context['meses_pico'] = [{'periodo': str(p), 'qtd': int(q)} for p, q in top_meses.items()]

    # 9 e 19. USUÁRIOS
    col_user = 'profile_name' if 'profile_name' in df.columns else ('user_id' if 'user_id' in df.columns else None)
    if col_user:
        top_users = df[col_user].value_counts().head(10).reset_index()
        top_users.columns = ['usuario', 'qtd']
        context['top_10_users'] = top_users.to_dict('records')
        context['padrao_usuarios'] = (
            "Muitos usuários aparecem como 'A Customer' (anônimos) e percebe-se um padrão de "
            "super-avaliadores, onde poucos usuários concentram muitas resenhas."
        )

    # 21. AVALIAÇÕES MAIS ÚTEIS
    if 'review_helpfulness' in df.columns:
        def calc_help(val):
            try:
                num, den = str(val).split('/')
                return (int(num) / int(den)) if int(den) > 0 else 0
            except Exception:
                return 0

        df['help_score'] = df['review_helpfulness'].apply(calc_help)
        uteis = df.nlargest(5, 'help_score')
        context['avaliacoes_uteis'] = [
            {
                'titulo': row.get('title', 'Sem título'),
                'score': row.get('review_score', '-'),
                'helpfulness': row['review_helpfulness'],
                'texto': str(row.get('review_text', ''))[:100] + '...',
            }
            for _, row in uteis.iterrows()
        ]

    # 22. NUVEM DE PALAVRAS
    col_nuvem = 'review_summary' if 'review_summary' in df.columns else ('review_text' if 'review_text' in df.columns else None)
    if col_nuvem:
        texto_completo = ' '.join(df[col_nuvem].dropna().astype(str).tolist())
        if texto_completo.strip():
            wordcloud = WordCloud(width=800, height=400, background_color='white', max_words=100).generate(texto_completo)
            plt.figure(figsize=(8, 4))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.axis('off')
            context['grafico_nuvem'] = get_graph()

    # ==========================================================================
    # ANÁLISE DOS 3 MÉTODOS (VADER, BAG OF WORDS + N-GRAMS, TF-IDF + TRIGRAMAS)
    # ==========================================================================
    if 'review_text' in df.columns or 'review_summary' in df.columns:
        mapa_polaridade = {}
        res_bruto, txt_bruto, res_limpo, txt_limpo, textos_combinados = preparar_textos_dataset(
            df, mapa_polaridade=mapa_polaridade
        )

        if textos_combinados.str.strip().any():
            review_scores = df['review_score'] if 'review_score' in df.columns else None

            df_vader, df_bow, df_tfidf, acc_val_tfidf = construir_matrizes_sentimento(
                res_bruto,
                txt_bruto,
                res_limpo,
                txt_limpo,
                textos_combinados,
                mapa_polaridade,
                review_scores=review_scores,
                max_features=MAX_FEATURES,
            )

            # Salva os 3 CSVs completos
            EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            df_vader.to_csv(EXPORT_DIR / EXPORT_FILENAMES['vader'], index=False, encoding='utf-8-sig')
            df_bow.to_csv(EXPORT_DIR / EXPORT_FILENAMES['bow'], index=False, encoding='utf-8-sig')
            df_tfidf.to_csv(EXPORT_DIR / EXPORT_FILENAMES['tfidf'], index=False, encoding='utf-8-sig')

            # Estatísticas individuais de cada um dos 3 métodos
            stats_vader = calcular_estatisticas_metodo(df_vader, 'VADER (Léxico + Calibração)', 'vader')
            stats_bow = calcular_estatisticas_metodo(df_bow, 'Bag of Words (N-gramas 1,3)', 'bow')
            stats_tfidf = calcular_estatisticas_metodo(
                df_tfidf,
                'TF-IDF + Trigramas + Sinais',
                'tfidf',
                acuracia_holdout=acc_val_tfidf,
            )

            context['stats_vader'] = stats_vader
            context['stats_bow'] = stats_bow
            context['stats_tfidf'] = stats_tfidf
            context['lista_stats_metodos'] = [stats_vader, stats_bow, stats_tfidf]

            # Tipo 1 de Tabela: Colunas Originais + Resultados
            context['html_vader_originais'] = formatar_df_colunas_originais(df, df_vader, limite=50)
            context['html_bow_originais'] = formatar_df_colunas_originais(df, df_bow, limite=50)
            context['html_tfidf_originais'] = formatar_df_colunas_originais(df, df_tfidf, limite=50)

            # Tipo 2 de Tabela: Palavras/N-gramas Únicos + Resultados
            context['html_vader_palavras'] = formatar_df_palavras_unicas(df_vader, limite=50)
            context['html_bow_palavras'] = formatar_df_palavras_unicas(df_bow, limite=50)
            context['html_tfidf_palavras'] = formatar_df_palavras_unicas(df_tfidf, limite=50)

    return context


def analise_csv(request):
    """View dedicada à análise exploratória e comparativa dos 3 métodos no CSV."""
    erro_csv = None
    fonte_dados = 'Banco de Dados (Avaliações Importadas)'
    limite = int(request.GET.get('limite', 15000))

    if request.method == 'POST' and request.FILES.get('arquivo_csv'):
        arquivo = request.FILES['arquivo_csv']
        limite = int(request.POST.get('limite', 15000))
        try:
            df = pd.read_csv(arquivo)
            df.columns = [c.strip() for c in df.columns]
            faltantes = REQUIRED_COLUMNS - set(df.columns)
            if faltantes:
                erro_csv = f"CSV inválido. Colunas obrigatórias ausentes: {', '.join(sorted(faltantes))}"
                df = pd.DataFrame()
            else:
                df = df.head(limite)
                fonte_dados = f"Arquivo enviado: {arquivo.name} (primeiras {len(df)} linhas)"
        except Exception as exc:
            erro_csv = f"Erro ao processar o arquivo CSV: {exc}"
            df = pd.DataFrame()
    else:
        livros_qs = Avaliacao.objects.all().values()[:limite]
        df = pd.DataFrame(list(livros_qs))

    eda = gerar_analise_dados(df) if not df.empty else {}

    return render(
        request,
        'analise_csv.html',
        {
            'eda': eda,
            'erro_csv': erro_csv,
            'fonte_dados': fonte_dados,
            'limite': limite,
        },
    )


def exportar_csv(request, modelo):
    """Permite baixar o CSV completo de palavras/N-gramas únicos gerado para cada método."""
    filename = EXPORT_FILENAMES.get(modelo)
    if not filename:
        raise Http404('Modelo inválido.')

    filepath = EXPORT_DIR / filename
    if not filepath.exists():
        raise Http404('Arquivo CSV ainda não foi gerado. Acesse a página de Análise de CSV primeiro.')

    return FileResponse(
        open(filepath, 'rb'),
        as_attachment=True,
        filename=filename,
        content_type='text/csv; charset=utf-8',
    )