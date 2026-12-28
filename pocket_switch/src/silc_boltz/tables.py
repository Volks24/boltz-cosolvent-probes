"""Tablas PNG para el paper (matplotlib, mismo estilo que las figuras)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
RULE, SURFACE, BAND = "#c3c2b7", "#fcfcfb", "#f3f2ee"


def draw_table(df, title, path, note=None, bold_last_col=True, first_col_w=1.6, col_w=0.9,
               col_groups=None, text_cols=False, group_rules=False, row_h=0.28, font=8.5):
    """Dibuja df como tabla. Indice = primera columna (su nombre va en el encabezado).

    col_w: ancho (pulgadas) de cada columna, un numero o una lista.
    col_groups: [(etiqueta, n_columnas), ...] encabezado agrupado sobre las columnas.
    text_cols: columnas alineadas a la izquierda (texto) en vez de a la derecha.
    group_rules: linea fina antes de cada fila cuyo indice no esta vacio (bloques).
    bold_last_col: ultima columna en negrita (p. ej. 'All').
    """
    ncol = len(df.columns)
    widths = [first_col_w] + (list(col_w) if isinstance(col_w, (list, tuple)) else [col_w] * ncol)
    x = [0.0]
    for w in widths:
        x.append(x[-1] + w)
    total_w = x[-1]
    n_head = 2 if col_groups else 1
    nrow = len(df)
    top_pad, bottom_pad = 0.55, (0.45 if note else 0.15)
    height = top_pad + row_h * (n_head + nrow) + bottom_pad
    fig = plt.figure(figsize=(total_w + 0.2, height))
    ax = fig.add_axes([0.1 / (total_w + 0.2), 0, total_w / (total_w + 0.2), 1])
    ax.set_xlim(0, total_w)
    ax.set_ylim(height, 0)
    ax.axis("off")
    fig.patch.set_facecolor(SURFACE)

    ax.text(0, 0.3, title, fontsize=font + 1.5, fontweight="bold", color=INK, va="center")
    y = top_pad
    ax.axhline(y, color=INK2, lw=1.0)

    def cell(i, yc, s, bold=False, color=INK, head=False):
        left = i == 0 or (text_cols and i > 0)
        xp = x[i] + 0.06 if left else x[i + 1] - 0.06
        ax.text(xp, yc, str(s), ha="left" if left else "right", va="center", fontsize=font,
                fontweight="bold" if bold else "normal", color=color)

    if col_groups:
        k = 1
        for label, n in col_groups:
            xa, xb = x[k] + 0.06, x[k + n] - 0.06
            ax.text((xa + xb) / 2, y + row_h / 2, label, ha="center", va="center", fontsize=font,
                    color=INK2, fontweight="bold")
            ax.plot([xa, xb], [y + row_h - 0.03] * 2, color=RULE, lw=0.8)
            k += n
        y += row_h
    cell(0, y + row_h / 2, df.index.name or "", bold=True, color=INK2)
    for i, c in enumerate(df.columns, 1):
        cell(i, y + row_h / 2, c, bold=True, color=INK2)
    y += row_h
    ax.axhline(y, color=INK2, lw=0.8)

    for r, (idx, row) in enumerate(df.iterrows()):
        if group_rules and r and str(idx):
            ax.axhline(y, color=RULE, lw=0.5)
        is_total = str(idx).lower() in ("total", "all", "all probes")
        if is_total:
            ax.add_patch(plt.Rectangle((0, y), total_w, row_h, color=BAND, lw=0, zorder=0))
        cell(0, y + row_h / 2, idx, bold=is_total)
        for i, v in enumerate(row.values, 1):
            cell(i, y + row_h / 2, "" if v is None else v, bold=is_total or (bold_last_col and i == ncol))
        y += row_h
    ax.axhline(y, color=INK2, lw=1.0)
    if note:
        ax.text(0, y + 0.22, note, fontsize=font - 1.5, color=MUTED, va="center", wrap=True)
    fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
