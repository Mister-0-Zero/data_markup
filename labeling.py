# labeling.py
from __future__ import annotations
import re
import csv
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

import pandas as pd

from data_io import SheetsCfg, load_names, write_check_comment_inplace
from retrieval import shortlist_for_name
from prompts import system_prompt, make_prompt
from llm_client import LLMClient, LLMConfig, ask_label_line


_RESP_RE = re.compile(r"^\s*([123])(?:\s+(.+))?\s*$")


@dataclass
class LabelingCfg:
    topk: int = 10
    desc_trim: int = 300
    log_path: Optional[str] = ".data/label_logs/labeling_log.csv"
    dry_run: bool = False  # если True — не пишем обратно в Excel
    batch_size: int = 1    # на будущее; сейчас 1 строка = 1 запрос


class Labeler:
    def __init__(self, sheets_cfg: SheetsCfg, llm_client: LLMClient, labeling_cfg: Optional[LabelingCfg] = None):
        self.sheets_cfg = sheets_cfg
        self.client = llm_client
        self.cfg = labeling_cfg or LabelingCfg()
        self._sys = system_prompt()

    @staticmethod
    def _normalize_comment_to_shortlist(comment: str, shortlist: List[Dict[str, Any]]) -> str:
        """Если модель вернула не точное имя категории, попробуем мягко сопоставить её с кандидатами.
        1) Точное совпадение → ок
        2) Подстрока / развернутая форма → берём кандидат, который почти совпал
        Иначе оставляем как есть — верхний уровень решит (можно ретраить).
        """
        cand_names = [c["category"] for c in shortlist]
        if comment in ("", "-"):
            return comment
        # точное совпадение
        if comment in cand_names:
            return comment
        # простая нормализация по подстроке
        cl = comment.lower()
        for cn in cand_names:
            if cl in cn.lower() or cn.lower() in cl:
                return cn
        return comment

    def _decide_fill(self, resp: str, shortlist: List[Dict[str, Any]]) -> Tuple[Optional[int], Optional[str]]:
        """Парсит ответ модели вида "<число> <комментарий>" и приводит comment к кандидату из shortlist.
        Возвращает (check, comment). Для check=1 ставим comment='-'.
        """
        m = _RESP_RE.match(resp or "")
        if not m:
            return None, None
        check = int(m.group(1))
        raw_comment = (m.group(2) or "-").strip()
        if check == 1:
            return 1, "-"
        # для 2/3 нормализуем комментарий к ближайшему из shortlist
        norm_comment = self._normalize_comment_to_shortlist(raw_comment, shortlist)
        return check, norm_comment

    def label_names_df(self, df_names: pd.DataFrame, embedder, retriever) -> pd.DataFrame:
        """Основной цикл: для каждой строки формируем shortlist → промпт → LLM → парсим → обновляем check/comment."""
        out = df_names.copy()
        out["check"] = out["check"].copy()
        out["comment"] = out["comment"].copy()

        # Логирование (по желанию)
        if self.cfg.log_path:
            import os
            os.makedirs(os.path.dirname(self.cfg.log_path), exist_ok=True)
            log_f = open(self.cfg.log_path, "a", newline="", encoding="utf-8")
            logger = csv.writer(log_f)
            # заголовок — только если файл пуст
            if log_f.tell() == 0:
                logger.writerow(["name", "current_category", "shortlist", "llm_raw", "check", "comment"]) 
        else:
            log_f = None
            logger = None

        try:
            for idx, row in out.iterrows():
                name = str(row.get("name", "")).strip()
                curr_cat = str(row.get("category", "")).strip()

                # пустые имена — пропускаем
                if not name:
                    continue

                # shortlist кандидатов (категория + краткое описание по "Описание категории")
                cands = shortlist_for_name(name, embedder, retriever, k=self.cfg.topk, desc_trim=self.cfg.desc_trim)

                # Собираем промпт и вызываем LLM
                prompt = make_prompt(name=name, current_category=curr_cat, candidates=cands)
                resp = ask_label_line(self.client, prompt, system=self._sys)

                # Парсим и нормализуем
                check, comment = self._decide_fill(resp, cands)
                if check is None:
                    # если формат сломан — считаем сомнительным
                    check, comment = 2, "-"

                # Записываем в датафрейм (категорию НЕ меняем)
                out.at[idx, "check"] = check
                out.at[idx, "comment"] = comment

                # Лог
                if logger:
                    logger.writerow([
                        name,
                        curr_cat,
                        "; ".join(f"{c['category']}" for c in cands),
                        resp,
                        check,
                        comment,
                    ])
        finally:
            if log_f:
                log_f.close()

        return out


# ----------------------
# High-level helper
# ----------------------

def run_labeling(
    sheets_cfg: SheetsCfg,
    embedder,
    retriever,
    llm_client: LLMClient,
    labeling_cfg: Optional[LabelingCfg] = None,
) -> pd.DataFrame:
    """Загрузить лист "Наименования", выполнить разметку, записать check/comment обратно (если не dry_run)."""
    lab = Labeler(sheets_cfg, llm_client, labeling_cfg)
    df_names = load_names(sheets_cfg)
    df_labeled = lab.label_names_df(df_names, embedder, retriever)

    if not lab.cfg.dry_run:
        write_check_comment_inplace(sheets_cfg, df_labeled)

    return df_labeled
