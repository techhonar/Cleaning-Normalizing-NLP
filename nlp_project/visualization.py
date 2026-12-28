"""
Persian-Aware Matplotlib Visualizations for the NLP Course Project
===================================================================
Configures Vazirmatn / Noto / DejaVu fonts and handles Persian RTL typography
cleanly across both Matplotlib >= 3.11 (which natively supports HarfBuzz/FriBidi
RTL shaping) and older Matplotlib versions (< 3.11 via `arabic_reshaper` + `python-bidi`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import arabic_reshaper
import matplotlib
import numpy as np
import pandas as pd
from bidi.algorithm import get_display
from sklearn.decomposition import PCA

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

# Matplotlib 3.11+ natively reshapes and reorders Arabic/Persian via HarfBuzz + FriBidi;
# running arabic_reshaper + python-bidi on top of 3.11+ would double-reverse Persian labels!
_MPL_VER = tuple(int(p) for p in matplotlib.__version__.split(".")[:2])
_NATIVE_RTL = _MPL_VER >= (3, 11)

FONT_CANDIDATES = (
    "/usr/share/fonts/vazirmatn/Vazirmatn-Regular.ttf",
    "/usr/share/fonts/vazirmatn/Vazirmatn-Medium.ttf",
    "/usr/share/fonts/noto/NotoNaskhArabic-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansArabic-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)

PALETTE = {
    "navy": "#1E3A5F",
    "teal": "#0D9488",
    "amber": "#D97706",
    "coral": "#E11D48",
    "indigo": "#4F46E5",
    "slate": "#475569",
    "emerald": "#059669",
    "purple": "#7C3AED",
}


def setup_persian_matplotlib() -> str:
    """Register the best available Persian font and configure clean matplotlib styling."""
    chosen_font = "DejaVu Sans"
    for path_str in FONT_CANDIDATES:
        p = Path(path_str)
        if p.is_file():
            fm.fontManager.addfont(str(p))
            chosen_font = fm.FontProperties(fname=str(p)).get_name()
            break

    plt.rcParams.update(
        {
            "font.family": chosen_font,
            "axes.unicode_minus": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "axes.titlesize": 12.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
        }
    )
    return chosen_font


def fa(text: str) -> str:
    """Format Persian text properly for the active Matplotlib version."""
    s = str(text)
    if _NATIVE_RTL:
        # Prefix with Right-to-Left Mark (\u200f) so mixed Persian+English titles stay RTL
        return "\u200f" + s
    return get_display(arabic_reshaper.reshape(s))


def plot_dataset_and_preprocessing(
    df: pd.DataFrame,
    corpus_stats: Dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 1: Dataset category distribution (EDA) + Preprocessing token/vocab funnel."""
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=160)

    # Panel A: Balanced 5-category distribution
    cat_counts = df["categories"].value_counts()
    colors = [PALETTE["navy"], PALETTE["teal"], PALETTE["amber"], PALETTE["indigo"], PALETTE["coral"]]
    bars = axes[0].bar([fa(c) for c in cat_counts.index], cat_counts.values, color=colors[: len(cat_counts)], width=0.56)
    axes[0].set_title(fa("توزیع متوازن ۵۰۰ خبر در ۵ دسته‌بندی (تحلیل اکتشافی)"), fontweight="bold", pad=12)
    axes[0].set_ylabel(fa("تعداد اسناد (خبر)"))
    axes[0].set_ylim(0, max(cat_counts.values) * 1.18)
    for bar, val in zip(bars, cat_counts.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 2.2, str(val), ha="center", va="bottom", fontweight="bold")

    # Panel B: Token & Vocabulary reduction funnel across Stage 1
    stages = corpus_stats["stages"]
    stage_labels = [
        fa("متن خام\n(split)"),
        fa("پس از توکن‌سازی\nو نرمال‌سازی"),
        fa("پس از حذف\nایست‌واژه‌ها"),
        fa("پس از ریشه‌یابی\n(Stemming)"),
    ]
    total_toks = [
        stages["raw"]["total_tokens"],
        stages["tokenized"]["total_tokens"],
        stages["stopword_removed"]["total_tokens"],
        stages["stemmed"]["total_tokens"],
    ]
    uniq_vocab = [
        stages["raw"]["unique_vocab"],
        stages["tokenized"]["unique_vocab"],
        stages["stopword_removed"]["unique_vocab"],
        stages["stemmed"]["unique_vocab"],
    ]

    x = np.arange(len(stage_labels))
    w = 0.36
    ax2 = axes[1]
    ax2_twin = ax2.twinx()
    b1 = ax2.bar(x - w / 2, [t / 1000 for t in total_toks], width=w, color=PALETTE["navy"], label=fa("کل توکن‌ها (هزار)"))
    b2 = ax2_twin.bar(x + w / 2, [v / 1000 for v in uniq_vocab], width=w, color=PALETTE["teal"], label=fa("اندازه واژگان یکتا (هزار)"))

    ax2.set_title(fa("قیف کاهش تعداد توکن و اندازه واژگان در مراحل پیش‌پردازش"), fontweight="bold", pad=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(stage_labels)
    ax2.set_ylabel(fa("تعداد کل توکن‌ها (هزار)"), color=PALETTE["navy"])
    ax2_twin.set_ylabel(fa("تعداد واژگان یکتا (هزار)"), color=PALETTE["teal"])
    ax2_twin.grid(False)
    ax2.set_ylim(0, max(total_toks) / 1000 * 1.26)
    ax2_twin.set_ylim(0, max(uniq_vocab) / 1000 * 1.26)

    for bar, val in zip(b1, total_toks):
        ax2.text(bar.get_x() + bar.get_width() / 2, val / 1000 + 2.2, f"{val:,}", ha="center", va="bottom", fontsize=8.3, color=PALETTE["navy"])
    for bar, val in zip(b2, uniq_vocab):
        ax2_twin.text(bar.get_x() + bar.get_width() / 2, val / 1000 + 0.35, f"{val:,}", ha="center", va="bottom", fontsize=8.3, color=PALETTE["teal"])

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_bow_analysis(bow_result: Dict[str, Any], out_path: Path) -> None:
    """Figure 2: Top 20 most frequent words in BoW + Zipf frequency distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=160)

    top20 = bow_result["freq_df"].head(20).iloc[::-1]
    y = np.arange(len(top20))
    axes[0].barh(y, top20["total_frequency"], color=PALETTE["indigo"], alpha=0.88)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([fa(w) for w in top20["word"]])
    axes[0].set_xlabel(fa("فراوانی کل در مجموعه داده (BoW)"))
    axes[0].set_title(fa("۲۰ واژه پرتکرار پس از پیش‌پردازش (ماتریس BoW)"), fontweight="bold", pad=12)
    for yi, cnt, df_cnt in zip(y, top20["total_frequency"], top20["document_frequency"]):
        axes[0].text(cnt + 15, yi, f"{cnt} ({df_cnt} doc)", va="center", fontsize=8.5, color="#1E293B")
    axes[0].set_xlim(0, top20["total_frequency"].max() * 1.26)

    # Panel B: Zipf's Law log-log rank vs frequency
    freqs = bow_result["freq_df"]["total_frequency"].values
    ranks = np.arange(1, len(freqs) + 1)
    axes[1].loglog(ranks, freqs, color=PALETTE["teal"], linewidth=2.2, label=fa("توزیع واقعی واژگان NLP_500"))
    zipf_ref = freqs[0] / (ranks ** 0.9)
    axes[1].loglog(ranks, zipf_ref, "--", color=PALETTE["coral"], linewidth=1.5, alpha=0.82, label=fa("منحنی مرجع قانون زیپف"))
    axes[1].set_title(fa("توزیع فراوانی واژگان در مقیاس لگاریتمی (قانون Zipf)"), fontweight="bold", pad=12)
    axes[1].set_xlabel(fa("رتبه واژه (Rank - مقیاس لگاریتمی)"))
    axes[1].set_ylabel(fa("فراوانی (Frequency - مقیاس لگاریتمی)"))
    axes[1].legend(frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_bow_vs_tfidf(
    tfidf_result: Dict[str, Any],
    sample_doc_idx: int,
    sample_doc_title: str,
    out_path: Path,
) -> None:
    """Figure 3: IDF vs DF curve + BoW vs TF-IDF weights on a representative news article."""
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.8), dpi=160)

    stats_df = tfidf_result["term_stats_df"]
    axes[0].scatter(
        stats_df["doc_freq"],
        stats_df["idf"],
        s=14,
        alpha=0.55,
        color=PALETTE["navy"],
        edgecolors="none",
    )
    axes[0].set_title(fa("رابطه معکوس فراوانی سند (DF) و وزن IDF"), fontweight="bold", pad=12)
    axes[0].set_xlabel(fa("تعداد اسناد شامل واژه (Document Frequency)"))
    axes[0].set_ylabel(fa("مقدار IDF = ln((1+N)/(1+DF)) + 1"))

    # Cleanly staggered annotations for top-DF words without overlap
    top_df_rows = stats_df.nlargest(4, "doc_freq").reset_index(drop=True)
    offsets = [(-48, 0.55), (38, 0.85), (-22, 1.35), (65, 0.25)]
    for (_, row), (dx, dy) in zip(top_df_rows.iterrows(), offsets):
        axes[0].annotate(
            fa(f"{row['word']} (DF={int(row['doc_freq'])})"),
            xy=(row["doc_freq"], row["idf"]),
            xytext=(row["doc_freq"] + dx, row["idf"] + dy),
            fontsize=8.5,
            arrowprops=dict(arrowstyle="->", color=PALETTE["coral"], lw=1.0),
        )

    # Panel B: Sample document BoW count vs TF-IDF weight
    top_terms = tfidf_result["sample_docs_top_terms"][sample_doc_idx][:10][::-1]
    words = [fa(t["word"]) for t in top_terms]
    bow_vals = [t["bow_count"] for t in top_terms]
    tfidf_vals = [t["tfidf_weight"] for t in top_terms]
    y = np.arange(len(words))
    h = 0.38

    ax_b = axes[1]
    ax_b_top = ax_b.twiny()
    ax_b.barh(y - h / 2, tfidf_vals, height=h, color=PALETTE["teal"], label=fa("وزن TF-IDF"))
    ax_b_top.barh(y + h / 2, bow_vals, height=h, color=PALETTE["amber"], alpha=0.85, label=fa("تعداد تکرار BoW"))
    ax_b.set_yticks(y)
    ax_b.set_yticklabels(words)
    ax_b.set_xlabel(fa("وزن TF-IDF (نرمال‌شده L2)"), color=PALETTE["teal"])
    ax_b_top.set_xlabel(fa("فراوانی خام در سند (BoW)"), color=PALETTE["amber"])
    ax_b_top.grid(False)
    short_title = sample_doc_title[:42] + ("…" if len(sample_doc_title) > 42 else "")
    ax_b.set_title(fa(f"مقایسه BoW و TF-IDF در سند نمونه #{sample_doc_idx}: {short_title}"), fontweight="bold", pad=26)

    l1, lb1 = ax_b.get_legend_handles_labels()
    l2, lb2 = ax_b_top.get_legend_handles_labels()
    ax_b.legend(l1 + l2, lb1 + lb2, loc="lower right", frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_cooccurrence_analysis(cooc_result: Dict[str, Any], out_path: Path) -> None:
    """Figure 4: Log-scaled Co-occurrence heatmap (top 16x16 words) + Top 15 PPMI pairs."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.6), dpi=160, gridspec_kw={"width_ratios": [1.15, 1.0]})

    sub_df = cooc_result["top_submatrix_df"].iloc[:16, :16]
    mat = np.log1p(sub_df.values)
    im = axes[0].imshow(mat, cmap="YlGnBu", aspect="auto")
    labels = [fa(w) for w in sub_df.index]
    axes[0].set_xticks(np.arange(len(labels)))
    axes[0].set_yticks(np.arange(len(labels)))
    axes[0].set_xticklabels(labels, rotation=45, ha="right", fontsize=8.8)
    axes[0].set_yticklabels(labels, fontsize=8.8)
    axes[0].grid(False)
    axes[0].set_title(fa("ماتریس هم‌وقوعی ۱۶ واژه پرتکرار (پنجره ۲±، مقیاس log(1+c))"), fontweight="bold", pad=12)
    cbar = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    cbar.set_label(fa("log(1 + تعداد هم‌وقوعی)"))

    for i in range(sub_df.shape[0]):
        for j in range(sub_df.shape[1]):
            raw_v = int(sub_df.values[i, j])
            if raw_v >= 25:
                txt_color = "white" if mat[i, j] > mat.max() * 0.58 else "#0F172A"
                axes[0].text(j, i, str(raw_v), ha="center", va="center", fontsize=7.2, color=txt_color)

    # Panel B: Top 15 strongest associations by PPMI (avoid Unicode arrow missing in Vazirmatn)
    top_ppmi = cooc_result["top_ppmi_pairs_df"].head(15).iloc[::-1]
    pair_labels = [fa(f"{r['word_1']}  /  {r['word_2']}") for _, r in top_ppmi.iterrows()]
    y = np.arange(len(pair_labels))
    bars = axes[1].barh(y, top_ppmi["ppmi"], color=PALETTE["coral"], alpha=0.86)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(pair_labels, fontsize=9.2)
    axes[1].set_xlabel(fa("امتیاز PPMI (میزان وابستگی معنایی)"))
    axes[1].set_title(fa("۱۵ جفت واژه با قوی‌ترین ارتباط هم‌وقوعی (بر اساس PPMI، حداقل ۱۲ رخداد)"), fontweight="bold", pad=12)
    axes[1].set_xlim(0, top_ppmi["ppmi"].max() * 1.26)
    for bar, (_, r) in zip(bars, top_ppmi.iterrows()):
        axes[1].text(
            bar.get_width() + 0.14,
            bar.get_y() + bar.get_height() / 2,
            f"{r['ppmi']:.2f} (n={int(r['cooccurrence_count'])})",
            va="center",
            fontsize=8.3,
        )

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_embeddings_projection(w2v_sg: Any, ft_sg: Any, out_path: Path) -> None:
    """Figure 5: 2D PCA projection of thematic Persian domain words in Word2Vec-SG vs FastText-SG."""
    clusters = {
        "نفت و انرژی": ["نفت", "نفتی", "گاز", "بشکه", "اوپک", "سوخت", "بنزین", "انرژی"],
        "پالایش و پخش": ["پالایشگاه", "پالایش", "پالایشی", "پالایشگاهی", "فرآورده", "جایگاه", "لوله"],
        "سلامت و جامعه": ["بیمارستان", "بیمار", "بیماری", "درمان", "کرونا", "پزشکی", "سلامت", "دانشگاه"],
        "مدیریت شهری": ["شهرداری", "شهردار", "شهر", "شهرستان", "شهروندان", "استان", "منطقه"],
        "اقتصاد و تجارت": ["اقتصاد", "اقتصادی", "صادرات", "صادراتی", "تولید", "قیمت", "بازار", "دلار"],
    }
    cluster_colors = [PALETTE["navy"], PALETTE["amber"], PALETTE["coral"], PALETTE["teal"], PALETTE["purple"]]

    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.4), dpi=160)
    for ax, (title, model) in zip(
        axes,
        [
            ("فضای برداری Word2Vec (Skip-gram) - نگاشت PCA دوبعدی", w2v_sg),
            ("فضای برداری FastText (Skip-gram) - نگاشت PCA دوبعدی", ft_sg),
        ],
    ):
        words, vecs, cl_ids = [], [], []
        for cname, wlist in clusters.items():
            for w in wlist:
                if w in model.wv.key_to_index:
                    words.append(w)
                    vecs.append(model.wv[w])
                    cl_ids.append(cname)
        coords = PCA(n_components=2, random_state=42).fit_transform(np.vstack(vecs))

        for idx, cname in enumerate(clusters.keys()):
            mask = [c == cname for c in cl_ids]
            pts = coords[mask]
            if len(pts):
                ax.scatter(
                    pts[:, 0], pts[:, 1], s=78, color=cluster_colors[idx],
                    label=fa(cname), alpha=0.9, edgecolors="white", linewidth=0.8
                )

        for (x_p, y_p), w in zip(coords, words):
            ax.annotate(fa(w), (x_p, y_p), xytext=(4, 4), textcoords="offset points", fontsize=8.6, color="#0F172A")

        ax.set_title(fa(title), fontweight="bold", pad=10)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(loc="best", fontsize=8.5, frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_w2v_vs_ft_comparison(
    w2v_evals: Dict[str, Dict[str, Any]],
    ft_evals: Dict[str, Dict[str, Any]],
    morph_rows: List[Dict[str, Any]],
    out_path: Path,
) -> None:
    """Figure 6: Semantic pair separation & morphological family cohesion (Word2Vec vs FastText)."""
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.8), dpi=160)

    # Panel A: Related vs Unrelated pair similarities across the 4 embedding models
    model_labels = ["Word2Vec\nCBOW", "Word2Vec\nSkip-gram", "FastText\nCBOW", "FastText\nSkip-gram"]
    eval_list = [w2v_evals["cbow"], w2v_evals["skipgram"], ft_evals["cbow"], ft_evals["skipgram"]]
    rel_means = [e["mean_related_similarity"] for e in eval_list]
    unrel_means = [e["mean_unrelated_similarity"] for e in eval_list]
    seps = [e["semantic_separation"] for e in eval_list]

    x = np.arange(len(model_labels))
    w = 0.27
    b1 = axes[0].bar(x - w, rel_means, width=w, color=PALETTE["teal"], label=fa("میانگین شباهت جفت‌های مرتبط"))
    b2 = axes[0].bar(x, unrel_means, width=w, color=PALETTE["coral"], label=fa("میانگین شباهت جفت‌های نامرتبط"))
    b3 = axes[0].bar(x + w, seps, width=w, color=PALETTE["navy"], label=fa("تفکیک معنایی (مرتبط - نامرتبط)"))
    axes[0].axhline(0.0, color="#64748B", linewidth=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(model_labels)
    axes[0].set_ylabel(fa("شباهت کسینوسی"))
    axes[0].set_title(fa("مقایسه تفکیک معنایی در مدل‌های Word2Vec و FastText"), fontweight="bold", pad=12)
    y_min = min(0.0, min(unrel_means) - 0.12)
    y_max = max(max(rel_means), max(seps)) * 1.24
    axes[0].set_ylim(y_min, y_max)
    for bars in (b1, b2, b3):
        for b in bars:
            val = b.get_height()
            va = "bottom" if val >= 0 else "top"
            offset = 0.015 if val >= 0 else -0.015
            axes[0].text(b.get_x() + b.get_width() / 2, val + offset, f"{val:.2f}", ha="center", va=va, fontsize=8.2)
    axes[0].legend(frameon=True, fontsize=8.5, loc="upper left")

    # Panel B: Morphological family cohesion (W2V-SG vs FT-SG)
    fam_labels = [fa(r["family"]) for r in morph_rows]
    w2v_morph = [r["w2v_skipgram_mean_sim"] for r in morph_rows]
    ft_morph = [r["ft_skipgram_mean_sim"] for r in morph_rows]
    y = np.arange(len(fam_labels))
    h = 0.36
    axes[1].barh(y - h / 2, w2v_morph, height=h, color=PALETTE["indigo"], label="Word2Vec (Skip-gram)")
    axes[1].barh(y + h / 2, ft_morph, height=h, color=PALETTE["emerald"], label="FastText (Skip-gram)")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(fam_labels)
    axes[1].set_xlabel(fa("میانگین شباهت کسینوسی درون خانواده صرفی"))
    axes[1].set_title(fa("انسجام برداری خانواده‌های صرفی فارسی (تأثیر زیرواژه‌های FastText)"), fontweight="bold", pad=36)
    axes[1].set_xlim(0, 1.08)
    for yi, wv_s, ft_s in zip(y, w2v_morph, ft_morph):
        axes[1].text(wv_s + 0.015, yi - h / 2, f"{wv_s:.2f}", va="center", fontsize=8.2)
        axes[1].text(ft_s + 0.015, yi + h / 2, f"{ft_s:.2f}", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["emerald"])
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, frameon=True, fontsize=8.6)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_hyperparameter_sensitivity(
    hyper_results: Dict[str, List[Dict[str, Any]]],
    out_path: Path,
) -> None:
    """Figure 7: Impact of vector_size, window, and epochs on Word2Vec-SG vs FastText-SG."""
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.0), dpi=160)
    specs = [
        ("vector_size", "اندازه بردار (vector_size)", axes[0]),
        ("window", "اندازه پنجره (window)", axes[1]),
        ("epochs", "تعداد دور آموزش (epochs)", axes[2]),
    ]

    for key, xlabel, ax in specs:
        rows = hyper_results[key]
        xs = [r["value"] for r in rows]
        w2v_p5 = [r["word2vec_sg"]["doc_precision_at_5"] * 100 for r in rows]
        ft_p5 = [r["fasttext_sg"]["doc_precision_at_5"] * 100 for r in rows]
        w2v_sep = [r["word2vec_sg"]["semantic_separation"] * 100 for r in rows]
        ft_sep = [r["fasttext_sg"]["semantic_separation"] * 100 for r in rows]

        ax.plot(xs, w2v_p5, "o-", color=PALETTE["indigo"], linewidth=2.2, label="W2V-SG Precision@5 (%)")
        ax.plot(xs, ft_p5, "s-", color=PALETTE["emerald"], linewidth=2.2, label="FT-SG Precision@5 (%)")
        ax.plot(xs, w2v_sep, "o--", color=PALETTE["amber"], linewidth=1.7, alpha=0.88, label=fa("تفکیک معنایی W2V-SG (×۱۰۰)"))
        ax.plot(xs, ft_sep, "s--", color=PALETTE["coral"], linewidth=1.7, alpha=0.88, label=fa("تفکیک معنایی FT-SG (×۱۰۰)"))

        ax.set_xticks(xs)
        ax.set_xlabel(fa(xlabel))
        ax.set_ylabel(fa("درصد / امتیاز (×۱۰۰)"))
        ax.set_title(fa(f"تأثیر {xlabel}"), fontweight="bold", pad=10)
        ax.legend(fontsize=7.8, frameon=True, loc="best")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_document_similarity_evaluation(
    sim_results: Dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 8: Overall & per-category document similarity retrieval evaluation (Precision@5 & Precision@1)."""
    eval_metrics = sim_results["eval_metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 5.9), dpi=160)

    methods_order = [
        ("tfidf", "TF-IDF"),
        ("w2v_cbow_mean", "W2V CBOW\n(میانگین)"),
        ("w2v_skipgram_mean", "W2V SG\n(میانگین)"),
        ("ft_cbow_mean", "FT CBOW\n(میانگین)"),
        ("ft_skipgram_mean", "FT SG\n(میانگین)"),
        ("w2v_skipgram_tfidf_weighted", "W2V SG\n(وزن TF-IDF)"),
        ("ft_skipgram_tfidf_weighted", "FT SG\n(وزن TF-IDF)"),
    ]
    labels = [fa(lbl) for _, lbl in methods_order]
    p5_vals = [eval_metrics[k]["precision_at_5"] * 100 for k, _ in methods_order]
    p1_vals = [eval_metrics[k]["precision_at_1"] * 100 for k, _ in methods_order]

    x = np.arange(len(methods_order))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, p5_vals, width=w, color=PALETTE["navy"], label="Precision@5 (%)")
    b2 = axes[0].bar(x + w / 2, p1_vals, width=w, color=PALETTE["teal"], label="Precision@1 (%)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.4)
    axes[0].set_ylabel(fa("دقت هم‌دسته‌ای بازیابی اسناد (%)"))
    axes[0].set_title(fa("مقایسه روش‌های شباهت اسناد (ارزیابی پسینی با categories)"), fontweight="bold", pad=36)
    axes[0].set_ylim(0, 100)
    for bars in (b1, b2):
        for b in bars:
            axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.8)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, frameon=True)

    # Panel B: Per-category Precision@5 for the 3 core methods
    cats = sorted(eval_metrics["tfidf"]["per_category_precision_at_5"].keys())
    cx = np.arange(len(cats))
    cw = 0.26
    for offset, (mkey, mlabel, color) in enumerate(
        [
            ("tfidf", "TF-IDF", PALETTE["navy"]),
            ("w2v_skipgram_mean", "Word2Vec SG (میانگین)", PALETTE["indigo"]),
            ("ft_skipgram_mean", "FastText SG (میانگین)", PALETTE["emerald"]),
        ]
    ):
        vals = [eval_metrics[mkey]["per_category_precision_at_5"][c] * 100 for c in cats]
        bars = axes[1].bar(cx + (offset - 1) * cw, vals, width=cw, color=color, label=fa(mlabel))
        for b in bars:
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=8.0)

    axes[1].set_xticks(cx)
    axes[1].set_xticklabels([fa(c) for c in cats], fontsize=9.2)
    axes[1].set_ylabel("Precision@5 (%)")
    axes[1].set_title(fa("عملکرد تفکیکی بازیابی اسناد مشابه در هر ۵ دسته‌بندی خبری"), fontweight="bold", pad=36)
    axes[1].set_ylim(0, 104)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, frameon=True, fontsize=8.3)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
