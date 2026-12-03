import base64
import io
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
from django.http import Http404, StreamingHttpResponse
from django.shortcuts import render
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer
from wordcloud import WordCloud

from .models import Avaliacao

# Download seguro apenas do léxico VADER
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)

sia = SentimentIntensityAnalyzer()
# Léxico expandido com termos literários (com hífen para texto bruto e sem hífen para texto limpo)
sia.lexicon.update({
    'page-turner': 2.8, 'pageturner': 2.8,
    'must-read': 2.7, 'mustread': 2.7,
    'well-written': 2.5, 'wellwritten': 2.5,
    'slow-paced': -1.4, 'slowpaced': -1.4,
    'masterpiece': 3.4, 'unputdownable': 3.0,
    'gripping': 2.4, 'captivating': 2.6, 'insightful': 2.3,
    'predictable': -1.8, 'cliche': -1.9, 'overrated': -2.0,
    'dull': -1.9, 'unreadable': -2.8, 'disappointing': -2.2,
    'mediocre': -1.6, 'waste': -2.2, 'boring': -2.1, 'useless': -2.4,
})

NEGACOES = {
    'no', 'not', 'nor', 'neither', 'never', 'none', 'cannot',
    'cant', 'wont', 'dont', 'didnt', 'doesnt', 'isnt', 'wasnt',
}

STOP_WORDS = {
    'the', 'and', 'is', 'in', 'to', 'of', 'it', 'that', 'was', 'for', 'on',
    'with', 'as', 'this', 'by', 'be', 'are', 'at', 'or', 'from', 'an', 'have',
    'has', 'had', 'he', 'she', 'they', 'we', 'you', 'i', 'my', 'his', 'her',
    'their', 'our', 'your', 'me', 'him', 'them', 'us', 'who', 'which', 'what',
    'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more',
    'most', 'other', 'some', 'such', 'only', 'own', 'same', 'so', 'than', 'too',
    'very', 'just', 'now', 'about', 'above', 'after', 'again', 'against', 'am',
    'because', 'been', 'before', 'being', 'below', 'between', 'during', 'into',
    'its', 'itself', 'off', 'once', 'out', 'over', 'then', 'there', 'these',
    'those', 'through', 'under', 'until', 'up', 'while',
} - NEGACOES

REQUIRED_COLUMNS = {
    'id_evaluation', 'title', 'price', 'user_id', 'profile_name',
    'review_helpfulness', 'review_score', 'review_time',
    'review_summary', 'review_text',
}

# Codificação numérica das classes para compatibilidade total com class_weight no scikit-learn
CLASSE_PARA_ID = {'Negativo': 0, 'Neutro': 1, 'Positivo': 2}
ID_PARA_CLASSE = np.array(['Negativo', 'Neutro', 'Positivo'])
PESOS_CLASSES = {0: 1.6, 1: 2.0, 2: 1.0}

MAX_FEATURES = 1500
EXPORT_FILENAMES = {
    'vader': 'analise_1_vader_nativo.csv',
    'vader_lr': 'analise_2_vader_reg_logistica.csv',
    'bow': 'analise_3_bag_of_words.csv',
    'tfidf': 'analise_4_tfidf.csv',
}

# Caches leves em memória (matrizes esparsas para CSV e pipelines treinados para a Home)
CACHE_EXPORTACAO = {}
MODELOS_HOME = {'vader_lr': None, 'bow': None, 'tfidf': None}


# ==============================================================================
# 1. PRÉ-PROCESSAMENTO VETORIZADO E FUNÇÕES AUXILIARES
# ==============================================================================

def limpar_series_texto(series):
    """Normaliza contrações, une compostos com hífen e remove stop words mantendo negações."""
    s = series.fillna('').astype(str).str.lower()
    s = s.str.replace(r"n't\b", ' not', regex=True)
    s = s.str.replace(r'(?<=[a-z])-(?=[a-z])', '', regex=True)
    s = s.str.replace(r'[^a-z\s]', ' ', regex=True)
    return s.apply(lambda t: ' '.join(w for w in t.split() if len(w) > 1 and w not in STOP_WORDS))


def limpar_texto_unico(text):
    return limpar_series_texto(pd.Series([text])).iloc[0]


def rotular_score(score, pos=0.05, neg=-0.05):
    return 'Positivo' if score >= pos else ('Negativo' if score <= neg else 'Neutro')


def rotular_nota_real(nota):
    if pd.isna(nota):
        return 'Indefinido'
    return 'Negativo' if nota <= 2 else ('Neutro' if nota == 3 else 'Positivo')


# ==============================================================================
# 2. VIEW HOME (ANÁLISE DE TEXTO DIGITADO)
# ==============================================================================

def _extrair_termos_e_polaridades(tokens):
    """Agrupa bigramas de negação (ex.: 'not good' -> -1.406) e consulta o sia.lexicon."""
    termos = []
    vistas = set()
    i = 0

    while i < len(tokens):
        w = tokens[i]
        if w in NEGACOES and i + 1 < len(tokens):
            prox = tokens[i + 1]
            bigrama = f'{w} {prox}'
            val_prox = sia.lexicon.get(prox, 0.0)
            pol = round(-val_prox * 0.74, 4) if val_prox != 0.0 else -0.75
            if bigrama not in vistas:
                termos.append((bigrama, pol))
                vistas.add(bigrama)
            i += 2
            continue

        if w not in vistas:
            termos.append((w, round(float(sia.lexicon.get(w, 0.0)), 4)))
            vistas.add(w)
        i += 1

    return termos


def _garantir_modelos_home():
    """Carrega e treina VADER+LR, BoW e TF-IDF a partir do banco se a Home abrir antes do CSV."""
    if all(MODELOS_HOME.values()):
        return

    qs = Avaliacao.objects.all().values('review_summary', 'review_text', 'review_score')[:15000]
    df_db = pd.DataFrame(list(qs))
    if df_db.empty:
        return

    df_db['review_score'] = pd.to_numeric(df_db['review_score'], errors='coerce')
    res_bruto = df_db['review_summary'].fillna('').astype(str)
    txt_bruto = df_db['review_text'].fillna('').astype(str)
    textos_brutos = [
        f'{r}. {t}'.strip() if r and t else (r or t)
        for r, t in zip(res_bruto, txt_bruto)
    ]

    res = limpar_series_texto(res_bruto)
    txt = limpar_series_texto(txt_bruto)
    textos_limpos = (res + ' ' + res + ' ' + txt).str.strip().values
    if any(textos_limpos):
        avaliar_e_treinar_modelos(textos_limpos, textos_brutos, review_scores=df_db['review_score'])


def _predizer_metodo(chave, texto_limpo, fallback_score):
    pipe = MODELOS_HOME.get(chave)
    if pipe is None:
        return fallback_score, rotular_score(fallback_score, pos=0.05, neg=-0.05)

    probas = pipe.predict_proba([texto_limpo])[0]
    classes_int = list(pipe.named_steps['clf'].classes_)
    p_pos = probas[classes_int.index(2)] if 2 in classes_int else 0.0
    p_neg = probas[classes_int.index(0)] if 0 in classes_int else 0.0
    pred_id = int(pipe.predict([texto_limpo])[0])
    return round(float(p_pos - p_neg), 4), str(ID_PARA_CLASSE[pred_id])


def analyze_user_comment(text):
    if not text or not isinstance(text, str):
        return None

    _garantir_modelos_home()

    # 1. VADER Nativo (Sem Regressão Logística) no texto original bruto
    scores_normal = sia.polarity_scores(text)
    compound_nativo = round(float(scores_normal['compound']), 4)
    rotulo_normal = rotular_score(compound_nativo, pos=0.05, neg=-0.05)

    # 2. Pós-processamento com termos compostos e inversão por negação
    limpo = limpar_texto_unico(text)
    termos_pol = _extrair_termos_e_polaridades(limpo.split())
    valencias = [pol for _, pol in termos_pol]

    soma = sum(valencias)
    compound_lexico = round(float(soma / np.sqrt(soma ** 2 + 15.0)), 4)

    # 3. Predição nos 3 modelos calibrados (VADER + Reg. Logística, BoW e TF-IDF)
    score_vader_lr, rotulo_vader_lr = _predizer_metodo('vader_lr', limpo, compound_lexico)
    score_bow, rotulo_bow = _predizer_metodo('bow', limpo, compound_lexico)
    score_tfidf, rotulo_tfidf = _predizer_metodo('tfidf', limpo, compound_lexico)

    total = max(len(valencias), 1)
    pos_c = sum(1 for v in valencias if v > 0)
    neg_c = sum(1 for v in valencias if v < 0)

    return {
        'original_text': text,
        'texto_limpo': limpo,
        'sentiment_normal': rotulo_normal,
        'scores_normal': scores_normal,
        'sentiment_processado': rotular_score(compound_lexico, pos=0.05, neg=-0.05),
        'scores_processado': {
            'pos': round(pos_c / total, 3),
            'neu': round((total - pos_c - neg_c) / total, 3),
            'neg': round(neg_c / total, 3),
            'compound': compound_lexico,
        },
        'comparativo_metodos': {
            'vader': {'score': compound_nativo, 'rotulo': rotulo_normal},
            'vader_lr': {'score': score_vader_lr, 'rotulo': rotulo_vader_lr},
            'bow': {'score': score_bow, 'rotulo': rotulo_bow},
            'tfidf': {'score': score_tfidf, 'rotulo': rotulo_tfidf},
        },
        'palavras_detalhes': [
            {'palavra': termo, 'polaridade': pol} for termo, pol in termos_pol
        ],
    }


def home(request):
    comment = request.POST.get('comment_text', '').strip() if request.method == 'POST' else ''
    result = analyze_user_comment(comment) if comment else None
    return render(request, 'home.html', {'result': result, 'comment': comment})


# ==============================================================================
# 3. MODELAGEM DO CSV: VADER NATIVO + VADER COM REG. LOGÍSTICA + BOW + TF-IDF
# ==============================================================================

def avaliar_e_treinar_modelos(textos_limpos, textos_brutos, review_scores=None):
    """
    1. VADER Nativo (sem Reg. Logística): sia.polarity_scores() no texto bruto.
    2. VADER + Reg. Logística: léxico/unigramas + Normalizer + LogisticRegression (Out-of-Fold).
    3. Bag of Words: N-gramas (1,2) + Normalizer + LogisticRegression (Out-of-Fold).
    4. TF-IDF: N-gramas (1,2) sublinear + LogisticRegression (Out-of-Fold).
    """
    min_df = 2 if len(textos_limpos) >= 20 else 1

    y_real = None
    mask_val = None
    usar_cv = False

    if review_scores is not None:
        y_real = pd.Series(review_scores).reset_index(drop=True).apply(rotular_nota_real)
        mask_val = (y_real != 'Indefinido').values
        contagens = y_real[mask_val].value_counts()
        if mask_val.sum() >= 30 and len(contagens) >= 2 and (contagens >= 3).all():
            usar_cv = True

    resultados = {}

    def _montar_df_meta(scores_arr, rotulos_arr):
        df_m = pd.DataFrame({'Pontuação Geral': scores_arr, 'Análise de Sentimento': rotulos_arr})
        if y_real is not None:
            df_m['review_score'] = pd.Series(review_scores).reset_index(drop=True)
            df_m['Sentimento Real (review_score)'] = y_real
            df_m['Comparação'] = np.where(
                y_real == 'Indefinido',
                'Indefinido',
                np.where(df_m['Análise de Sentimento'] == y_real, 'Correto', 'Incorreto'),
            )
        return df_m

    # --------------------------------------------------------------------------
    # 1. VADER NATIVO (SEM REGRESSÃO LOGÍSTICA - TEXTO ORIGINAL)
    # --------------------------------------------------------------------------
    scores_vader = np.array(
        [round(float(sia.polarity_scores(str(t))['compound']), 4) for t in textos_brutos],
        dtype=np.float64,
    )
    rotulos_vader = np.array([rotular_score(s, pos=0.05, neg=-0.05) for s in scores_vader])

    vec_vader = CountVectorizer(
        ngram_range=(1, 1),
        max_features=MAX_FEATURES,
        min_df=min_df,
        binary=True,
        dtype=np.float32,
    )
    X_vader_bin = vec_vader.fit_transform(textos_limpos)
    termos_vader = vec_vader.get_feature_names_out()
    pol_vader = np.array([sia.lexicon.get(t, 0.0) for t in termos_vader], dtype=np.float32)
    X_vader_export = X_vader_bin.multiply(pol_vader).tocsr()

    df_meta_vader = _montar_df_meta(scores_vader, rotulos_vader)
    CACHE_EXPORTACAO['vader'] = {
        'matrix': X_vader_export,
        'terms': termos_vader,
        'meta': df_meta_vader,
        'decimais': 3,
    }
    resultados['vader'] = (
        'VADER Nativo (Sem Reg. Logística)',
        X_vader_export,
        termos_vader,
        df_meta_vader,
        None,
        None,
        3,
    )

    # --------------------------------------------------------------------------
    # 2, 3 e 4. MODELOS COM REGRESSÃO LOGÍSTICA (OUT-OF-FOLD SEM VIÉS)
    # --------------------------------------------------------------------------
    modelos_ml = [
        (
            'vader_lr',
            'VADER + Reg. Logística (Calibrado)',
            Pipeline([
                ('vec', CountVectorizer(ngram_range=(1, 1), max_features=MAX_FEATURES, min_df=min_df, binary=True, dtype=np.float32)),
                ('norm', Normalizer()),
                ('clf', LogisticRegression(max_iter=1000, C=1.5, class_weight=PESOS_CLASSES)),
            ]),
            3,
        ),
        (
            'bow',
            'Bag of Words (N-gramas 1,2)',
            Pipeline([
                ('vec', CountVectorizer(ngram_range=(1, 2), max_features=MAX_FEATURES, min_df=min_df, dtype=np.int16)),
                ('norm', Normalizer()),
                ('clf', LogisticRegression(max_iter=1000, C=1.5, class_weight=PESOS_CLASSES)),
            ]),
            0,
        ),
        (
            'tfidf',
            'TF-IDF + Bigramas (Reg. Logística)',
            Pipeline([
                ('vec', TfidfVectorizer(ngram_range=(1, 2), max_features=MAX_FEATURES, min_df=min_df, sublinear_tf=True, dtype=np.float32)),
                ('clf', LogisticRegression(max_iter=1000, C=1.5, class_weight=PESOS_CLASSES)),
            ]),
            4,
        ),
    ]

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    for chave, nome, pipe, decimais in modelos_ml:
        if usar_cv:
            y_val_int = y_real[mask_val].map(CLASSE_PARA_ID).values
            X_val = textos_limpos[mask_val]

            oof_probas = cross_val_predict(pipe, X_val, y_val_int, cv=cv, method='predict_proba')

            pipe.fit(X_val, y_val_int)
            MODELOS_HOME[chave] = pipe

            classes_int = list(pipe.named_steps['clf'].classes_)
            oof_ids = np.array([classes_int[i] for i in np.argmax(oof_probas, axis=1)])
            oof_preds = ID_PARA_CLASSE[oof_ids]
            acc_oof = round(float(accuracy_score(y_val_int, oof_ids) * 100), 2)
            bal_oof = round(float(balanced_accuracy_score(y_val_int, oof_ids) * 100), 2)

            vec = pipe.named_steps['vec']
            X_mat = vec.transform(textos_limpos)
            if chave == 'vader_lr':
                pol = np.array([sia.lexicon.get(t, 0.0) for t in vec.get_feature_names_out()], dtype=np.float32)
                X_export = X_mat.multiply(pol).tocsr()
            else:
                X_export = X_mat.tocsr()

            probas = pipe.predict_proba(textos_limpos)
            probas[mask_val] = oof_probas
            p_pos = probas[:, classes_int.index(2)] if 2 in classes_int else 0.0
            p_neg = probas[:, classes_int.index(0)] if 0 in classes_int else 0.0
            scores = np.round(p_pos - p_neg, 4)

            rotulos = ID_PARA_CLASSE[pipe.predict(textos_limpos)]
            rotulos[mask_val] = oof_preds
        else:
            vec = pipe.named_steps['vec']
            X_mat = vec.fit_transform(textos_limpos)
            pol = np.array([sia.lexicon.get(t, 0.0) for t in vec.get_feature_names_out()], dtype=np.float32)
            X_export = X_mat.multiply(pol).tocsr() if chave == 'vader_lr' else X_mat.tocsr()
            raw = np.asarray(X_mat.dot(pol)).ravel()
            scores = np.round(raw / np.sqrt(raw ** 2 + 15.0), 4)
            rotulos = np.array([rotular_score(s, pos=0.20, neg=-0.05) for s in scores])
            acc_oof = None
            bal_oof = None

        df_meta = _montar_df_meta(scores, rotulos)
        CACHE_EXPORTACAO[chave] = {
            'matrix': X_export,
            'terms': vec.get_feature_names_out(),
            'meta': df_meta,
            'decimais': decimais,
        }
        resultados[chave] = (nome, X_export, vec.get_feature_names_out(), df_meta, acc_oof, bal_oof, decimais)

    return resultados


def montar_estatisticas(nome, chave, matriz, df_meta, acc_oof, bal_oof):
    total = len(df_meta)
    scores = df_meta['Pontuação Geral']
    rotulos = df_meta['Análise de Sentimento']

    pos = int((rotulos == 'Positivo').sum())
    neu = int((rotulos == 'Neutro').sum())
    neg = int((rotulos == 'Negativo').sum())

    corretos = incorretos = 0
    acuracia = 0.0
    acc_cls = {'Positivo': 0.0, 'Neutro': 0.0, 'Negativo': 0.0}

    if 'Comparação' in df_meta.columns:
        val = df_meta[df_meta['Comparação'] != 'Indefinido']
        if len(val) > 0:
            corretos = int((val['Comparação'] == 'Correto').sum())
            incorretos = int((val['Comparação'] == 'Incorreto').sum())
            acuracia = round(corretos / len(val) * 100, 2)
            for cls in acc_cls:
                sub = val[val['Sentimento Real (review_score)'] == cls]
                if len(sub) > 0:
                    acc_cls[cls] = round(float((sub['Comparação'] == 'Correto').mean() * 100), 2)

    return {
        'nome': nome,
        'chave': chave,
        'total': total,
        'qtd_palavras_unicas': int(matriz.shape[1]),
        'positivos': pos,
        'positivos_pct': round(pos / max(total, 1) * 100, 1),
        'neutros': neu,
        'neutros_pct': round(neu / max(total, 1) * 100, 1),
        'negativos': neg,
        'negativos_pct': round(neg / max(total, 1) * 100, 1),
        'media_score': round(float(scores.mean()), 4) if total else 0.0,
        'mediana_score': round(float(scores.median()), 4) if total else 0.0,
        'desvio_score': round(float(scores.std()), 4) if total > 1 else 0.0,
        'min_score': round(float(scores.min()), 4) if total else 0.0,
        'max_score': round(float(scores.max()), 4) if total else 0.0,
        'sentimento_predominante': rotular_score(float(scores.mean())) if total else 'Neutro',
        'corretos': corretos,
        'incorretos': incorretos,
        'acuracia': acuracia,
        'acuracia_holdout': acc_oof,
        'acuracia_balanceada': bal_oof,
        'acuracia_pos': acc_cls['Positivo'],
        'acuracia_neu': acc_cls['Neutro'],
        'acuracia_neg': acc_cls['Negativo'],
    }


def html_tabela_originais(df_orig, df_meta, limite=50):
    cols_ignore = {'id', 'review_time_dt', 'ano_mes', 'help_score'}
    cols_orig = [c for c in df_orig.columns if c not in cols_ignore]
    cols_res = [
        c for c in ['Pontuação Geral', 'Análise de Sentimento', 'Sentimento Real (review_score)', 'Comparação']
        if c in df_meta.columns
    ]
    df_show = pd.concat(
        [df_orig.head(limite)[cols_orig].reset_index(drop=True), df_meta.head(limite)[cols_res].reset_index(drop=True)],
        axis=1,
    )
    return df_show.to_html(
        classes='dataframe table table-sm table-striped table-hover border text-start mt-2',
        index=False,
        justify='left',
    )


def html_tabela_palavras(matriz, termos, df_meta, limite=50, top_k=15, decimais=4):
    n_cols = matriz.shape[1]
    if n_cols > top_k:
        freq = np.asarray((matriz != 0).sum(axis=0)).ravel()
        idx = np.argsort(freq)[::-1][:top_k]
    else:
        idx = np.arange(n_cols)

    bloco = matriz[:limite, :][:, idx].toarray()
    bloco = bloco.astype(int) if decimais == 0 else np.round(bloco, decimais)
    df_show = pd.concat(
        [pd.DataFrame(bloco, columns=[termos[i] for i in idx]), df_meta.head(limite).reset_index(drop=True)],
        axis=1,
    )
    return df_show.to_html(
        classes='dataframe table table-sm table-striped table-hover border text-start mt-2',
        index=False,
        justify='left',
    )


# ==============================================================================
# 4. ANÁLISE EXPLORATÓRIA (EDA) E VIEWS CSV
# ==============================================================================

def _plot_b64():
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=90)
    plt.close()
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def gerar_analise_dados(df):
    if df.empty:
        return {}

    ctx = {'total_linhas': len(df), 'total_colunas': df.shape[1]}
    ctx['tipos_dados'] = [{'coluna': c, 'tipo': str(t)} for c, t in df.dtypes.items()]

    nulos = df.isnull().sum()
    ctx['dados_faltantes'] = [
        {'coluna': c, 'qtd': int(q), 'prop': round(q / len(df) * 100, 2)}
        for c, q in nulos[nulos > 0].sort_values(ascending=False).items()
    ]
    ctx['analise_colunas'] = (
        "As colunas mais relevantes são 'review_score', 'review_text', 'price' e 'review_helpfulness'."
    )

    if 'price' in df.columns:
        df['price'] = pd.to_numeric(df['price'], errors='coerce')
        ctx['preco_medio'] = round(float(df['price'].mean()), 2) if df['price'].notna().any() else 0
        ctx['livro_mais_caro'] = df.loc[df['price'].idxmax()]['title'] if df['price'].notna().any() else '-'
        ctx['preco_mais_caro'] = float(df['price'].max()) if df['price'].notna().any() else 0
        ctx['livros_preco_zero'] = int((df['price'] == 0).sum())

    if 'title' in df.columns:
        top_b = df['title'].value_counts().head(10)
        ctx['top_10_livros'] = [{'titulo': k, 'qtd_avaliacoes': int(v)} for k, v in top_b.items()]
        ctx['livros_unicos'] = int(df['title'].nunique())
        ctx['media_avals_por_livro'] = round(len(df) / max(ctx['livros_unicos'], 1), 2)

    if 'review_score' in df.columns:
        df['review_score'] = pd.to_numeric(df['review_score'], errors='coerce')
        ctx['media_notas'] = round(float(df['review_score'].mean()), 2)
        ctx['mediana_notas'] = float(df['review_score'].median())
        ctx['desvio_notas'] = round(float(df['review_score'].std()), 2)
        pos, neg = int((df['review_score'] >= 4).sum()), int((df['review_score'] <= 2).sum())
        ctx['comentario_sentimento'] = (
            f"Predominância de avaliações {'POSITIVAS' if pos > neg else 'NEGATIVAS'} ({pos} vs {neg})."
        )

        plt.figure(figsize=(5.5, 3.5))
        sns.countplot(x='review_score', data=df, hue='review_score', palette='viridis', legend=False)
        plt.title('Distribuição das Notas')
        ctx['grafico_notas'] = _plot_b64()

    if 'price' in df.columns and 'review_score' in df.columns:
        corr = df['price'].corr(df['review_score'])
        ctx['correlacao_preco_nota'] = round(float(corr), 3) if pd.notna(corr) else 0
        ctx['analise_correlacao'] = (
            'Forte correlação' if pd.notna(corr) and abs(corr) > 0.5
            else 'Não há tendência forte entre preço e nota.'
        )

        plt.figure(figsize=(5.5, 3.5))
        sns.scatterplot(x='price', y='review_score', data=df, alpha=0.4, color='#198754')
        plt.title('Preço vs Nota')
        ctx['grafico_scatter'] = _plot_b64()

        plt.figure(figsize=(5.5, 3.5))
        sns.boxplot(x='review_score', y='price', data=df, hue='review_score', palette='Set2', legend=False)
        plt.title('Preço por Nota')
        ctx['grafico_boxplot'] = _plot_b64()

    if 'review_time' in df.columns:
        dt = pd.to_datetime(df['review_time'], unit='s', errors='coerce')
        serie_tempo = dt.dt.to_period('M').value_counts().sort_index()
        plt.figure(figsize=(7, 3.5))
        serie_tempo.plot(color='#0d6efd', linewidth=1.8)
        plt.title('Evolução Temporal')
        ctx['grafico_temporal'] = _plot_b64()
        ctx['meses_pico'] = [{'periodo': str(p), 'qtd': int(q)} for p, q in serie_tempo.nlargest(3).items()]

    col_user = 'profile_name' if 'profile_name' in df.columns else ('user_id' if 'user_id' in df.columns else None)
    if col_user:
        ctx['top_10_users'] = [{'usuario': u, 'qtd': int(q)} for u, q in df[col_user].value_counts().head(10).items()]
        ctx['padrao_usuarios'] = "Concentração de resenhas em super-avaliadores e perfis anônimos ('A Customer')."

    if 'review_helpfulness' in df.columns:
        def _help(val):
            try:
                n, d = str(val).split('/')
                return int(n) / int(d) if int(d) > 0 else 0
            except Exception:
                return 0

        uteis = df.assign(_h=df['review_helpfulness'].apply(_help)).nlargest(5, '_h')
        ctx['avaliacoes_uteis'] = [
            {
                'titulo': r.get('title', '-'),
                'score': r.get('review_score', '-'),
                'helpfulness': r['review_helpfulness'],
                'texto': str(r.get('review_text', ''))[:100] + '...',
            }
            for _, r in uteis.iterrows()
        ]

    if 'review_summary' in df.columns:
        amostra_nuvem = ' '.join(df['review_summary'].dropna().astype(str).head(5000))
        if amostra_nuvem.strip():
            wc = WordCloud(width=700, height=350, background_color='white', max_words=80).generate(amostra_nuvem)
            plt.figure(figsize=(7, 3.5))
            plt.imshow(wc, interpolation='bilinear')
            plt.axis('off')
            ctx['grafico_nuvem'] = _plot_b64()

    # Pipeline de Sentimento (4 Métodos: VADER Nativo, VADER+LR, BoW e TF-IDF)
    if 'review_text' in df.columns or 'review_summary' in df.columns:
        res_bruto = df['review_summary'].fillna('').astype(str) if 'review_summary' in df.columns else pd.Series([''] * len(df))
        txt_bruto = df['review_text'].fillna('').astype(str) if 'review_text' in df.columns else pd.Series([''] * len(df))
        textos_brutos = [
            f'{r}. {t}'.strip() if r and t else (r or t)
            for r, t in zip(res_bruto, txt_bruto)
        ]

        res_limpo = limpar_series_texto(res_bruto)
        txt_limpo = limpar_series_texto(txt_bruto)
        textos_limpos = (res_limpo + ' ' + res_limpo + ' ' + txt_limpo).str.strip().values

        if any(textos_brutos):
            scores_reais = df['review_score'] if 'review_score' in df.columns else None
            modelos = avaliar_e_treinar_modelos(textos_limpos, textos_brutos, review_scores=scores_reais)

            lista_stats = []
            for chave in ['vader', 'vader_lr', 'bow', 'tfidf']:
                nome, mat, termos, df_meta, acc_oof, bal_oof, dec = modelos[chave]
                st = montar_estatisticas(nome, chave, mat, df_meta, acc_oof, bal_oof)
                ctx[f'stats_{chave}'] = st
                lista_stats.append(st)
                ctx[f'html_{chave}_originais'] = html_tabela_originais(df, df_meta)
                ctx[f'html_{chave}_palavras'] = html_tabela_palavras(mat, termos, df_meta, decimais=dec)

            ctx['lista_stats_metodos'] = lista_stats

    return ctx


def analise_csv(request):
    erro_csv = None
    fonte_dados = 'Banco de Dados (Avaliações Importadas)'
    limite = int(request.POST.get('limite', request.GET.get('limite', 15000)))

    if request.method == 'POST' and request.FILES.get('arquivo_csv'):
        arquivo = request.FILES['arquivo_csv']
        try:
            df = pd.read_csv(arquivo)
            df.columns = [c.strip() for c in df.columns]
            faltantes = REQUIRED_COLUMNS - set(df.columns)
            if faltantes:
                erro_csv = f"Colunas obrigatórias ausentes: {', '.join(sorted(faltantes))}"
                df = pd.DataFrame()
            else:
                df = df.head(limite)
                fonte_dados = f"Arquivo enviado: {arquivo.name} ({len(df)} linhas)"
        except Exception as exc:
            erro_csv = f"Erro ao ler CSV: {exc}"
            df = pd.DataFrame()
    else:
        df = pd.DataFrame(list(Avaliacao.objects.all().values()[:limite]))

    eda = gerar_analise_dados(df) if not df.empty else {}
    return render(
        request,
        'analise_csv.html',
        {'eda': eda, 'erro_csv': erro_csv, 'fonte_dados': fonte_dados, 'limite': limite},
    )


def exportar_csv(request, modelo):
    """Gera e transmite o CSV em streaming sob demanda direto da matriz esparsa."""
    payload = CACHE_EXPORTACAO.get(modelo)
    if not payload or modelo not in EXPORT_FILENAMES:
        raise Http404('Execute a análise primeiro para gerar os dados de exportação.')

    mat, terms, df_meta, dec = payload['matrix'], payload['terms'], payload['meta'], payload['decimais']
    meta_cols = list(df_meta.columns)
    meta_vals = df_meta.astype(str).values.tolist()

    def _escapar(val):
        s = str(val)
        if ',' in s or '"' in s or '\n' in s:
            return '"' + s.replace('"', '""') + '"'
        return s

    def stream():
        yield '\ufeff' + ','.join([_escapar(t) for t in terms] + [_escapar(c) for c in meta_cols]) + '\n'
        zero_row = ['0'] * mat.shape[1]
        fmt = f'{{:.{dec}f}}' if dec > 0 else None
        buf = []

        for r in range(mat.shape[0]):
            row = zero_row.copy()
            s, e = mat.indptr[r], mat.indptr[r + 1]
            for idx, val in zip(mat.indices[s:e], mat.data[s:e]):
                row[idx] = str(int(val)) if dec == 0 else fmt.format(val)
            buf.append(','.join(row) + ',' + ','.join(_escapar(v) for v in meta_vals[r]))
            if len(buf) >= 250:
                yield '\n'.join(buf) + '\n'
                buf.clear()
        if buf:
            yield '\n'.join(buf) + '\n'

    resp = StreamingHttpResponse(stream(), content_type='text/csv; charset=utf-8')
    resp['Content-Disposition'] = f'attachment; filename="{EXPORT_FILENAMES[modelo]}"'
    return resp