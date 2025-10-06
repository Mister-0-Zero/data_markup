from __future__ import annotations
import contextlib
from dataclasses import dataclass
from typing import List, Tuple, Optional
import pandas as pd
from openpyxl import load_workbook


@dataclass
class SheetsCfg:
    path: str
    sheet_cats: str = "Категории"
    sheet_names: str = "Наименования"
    start_row_cats: int = 291  # 1-based, включительно
    level2_col: str = "Уровень 2"
    cat_name_col: str = "Категория"
    cat_desc_col: str = "Описание категории"
    names_cols: Tuple[str, str, str, str] = ("name", "category", "check", "comment")


def load_categories(cfg: SheetsCfg) -> pd.DataFrame:
    """Загружаем лист "Категории", берём строки с 291-й и только где `Уровень 2 == 1`.
    Возвращаем с колонками [cat_name, cat_desc].
    """
    df = pd.read_excel(cfg.path, sheet_name=cfg.sheet_cats)
    # С 291-й строки (1-based) и дальше
    df = df.iloc[cfg.start_row_cats - 1 : ].copy()
    # Фильтр по уровню 2
    if cfg.level2_col in df.columns:
        with contextlib.suppress(Exception):
            df = df[df[cfg.level2_col] == 1]
    # Переименуем к единым именам
    out = pd.DataFrame()
    if cfg.cat_name_col in df.columns:
        out["cat_name"] = df[cfg.cat_name_col].astype(str).fillna("")
    else:
        # попытка угадать
        cand = next((c for c in df.columns if "катег" in str(c).lower()), None)
        out["cat_name"] = df[cand].astype(str) if cand else ""
    if cfg.cat_desc_col in df.columns:
        out["cat_desc"] = df[cfg.cat_desc_col].astype(str).fillna("")
    else:
        cand = next((c for c in df.columns if "описан" in str(c).lower()), None)
        out["cat_desc"] = df[cand].astype(str) if cand else ""
    out = out.reset_index(drop=True)
    return out


def load_names(cfg: SheetsCfg) -> pd.DataFrame:
    """Загружаем лист "Наименования" и возвращаем только нужные столбцы.
    Ничего не меняем в "category" — правила пользователя.
    """
    df = pd.read_excel(cfg.path, sheet_name=cfg.sheet_names)
    cols = list(cfg.names_cols)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"В листе '{cfg.sheet_names}' отсутствуют колонки: {missing}")
    return df[cols].copy()


def write_check_comment_inplace(cfg: SheetsCfg, df_names: pd.DataFrame) -> None:
    """Перезаписываем ТОЛЬКО столбцы check/comment в исходном Excel без изменения других листов.
    Предполагаем, что порядок строк совпадает с исходным файлом.
    """
    wb = load_workbook(cfg.path)
    if cfg.sheet_names not in wb.sheetnames:
        raise ValueError(f"Лист '{cfg.sheet_names}' не найден в книге")
    ws = wb[cfg.sheet_names]

    # Поиск индексов колонок по заголовку первой строки
    header_cells = next(ws.iter_rows(min_row=1, max_row=1))
    headers = {cell.value: idx for idx, cell in enumerate(header_cells, start=1)}

    if "check" not in headers or "comment" not in headers:
        raise ValueError("Не найдены колонки 'check' и/или 'comment' в заголовке листа 'Наименования'")

    col_check = headers["check"]
    col_comment = headers["comment"]

    # Записываем построчно, начиная со 2-й строки (после хедера)
    for i, (_, row) in enumerate(df_names.iterrows(), start=2):
        ws.cell(row=i, column=col_check, value=row.get("check"))
        ws.cell(row=i, column=col_comment, value=row.get("comment"))

    wb.save(cfg.path)

