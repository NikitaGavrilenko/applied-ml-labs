"""Build the Word report from experiment artifacts and verify saved table/image correspondence."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics
import zipfile

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
F = ROOT / "figures"
PATH = ROOT / "report_lab4.docx"
METRICS = dict(ndcg5="nDCG@5", recall5="Recall@5", recall10="Recall@10", mrr10="MRR@10")


def j(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def read(path):
    with (ROOT / path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def num(value, digits=3, signed=False):
    if value is None or value == "":
        return "—"
    flags = "+" if signed else ""
    return f"{float(value):{flags}.{digits}f}".replace(".", ",").replace("-", "−")


def integer(v):
    return f"{int(float(v)):,}".replace(",", " ") if v not in (None, "") else "—"


def interval(a, b, places=3, signs=False):
    return f"[{num(a, places, signs)} … {num(b, places, signs)}]"


def pp(value):
    return num(float(value)*100, 2, True)


def cell_prop(cell, name, fields):
    prop = OxmlElement(f"w:{name}")
    for k, v in fields.items():
        prop.set(qn(f"w:{k}"), str(v))
    cell._tc.get_or_add_tcPr().append(prop)


def hyperlink(paragraph, label, url):
    rel = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    elem = OxmlElement("w:hyperlink")
    elem.set(qn("r:id"), rel)
    r = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "214C70")
    props.append(color)
    r.append(props)
    t = OxmlElement("w:t")
    t.text = label
    r.append(t)
    elem.append(r)
    paragraph._p.append(elem)


def configure():
    d = Document()
    d.core_properties.title = "Лабораторная работа № 4. Методы оптимизации и стохастические процессы"
    d.core_properties.subject = "Оптимизация классификатора релевантности и LoRA-реранкера MIRACL-RU"
    sec = d.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin, sec.bottom_margin = Cm(1.9), Cm(1.8)
    sec.header_distance = sec.footer_distance = Cm(.8)
    for name in ("Normal", "Title", "Heading 1", "Heading 2", "Caption"):
        st = d.styles[name]
        st.font.name = "Times New Roman"
        st.font.color.rgb = RGBColor.from_string("20252A")
        st.font.size = Pt({"Normal":12,"Title":20,"Heading 1":15,"Heading 2":12,"Caption":10}[name])
        fonts = st.element.xpath("./w:rPr/w:rFonts")[0]
        for attr in list(fonts.attrib):
            if "theme" in attr.lower():
                del fonts.attrib[attr]
        for attr in ("eastAsia", "cs"):
            fonts.set(qn(f"w:{attr}"), "Times New Roman")
        pf = st.paragraph_format
        pf.space_after = Pt(6)
        pf.line_spacing = 1.10
        if name != "Normal":
            pf.space_before = Pt(7)
        if name == "Caption":
            st.font.italic = False
            st.font.bold = False
            pf.keep_with_next = False
            pf.space_before = Pt(2)
    for border in d.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    return d


def create():
    d = configure()
    recorded = []
    figures = []
    cfg = j("protocol.json")
    passport = j("data/passport.json")
    data_audit = j("results/data_audit.json")
    sel = j("results/selection.json")
    model = sel["selected_method"]
    main = read("results/comparison.csv")
    focal = next(r for r in main if r["method"] == model)
    best_val = max(main, key=lambda a: float(a["validation_mean"]))
    best_test = max(main, key=lambda a: float(a["mean"]))
    opt = j("results/transfer/selection.json")
    baseline = opt["baseline"]
    transfer = read("results/transfer/comparison.csv")
    n = transfer[0]
    transfer_run = j("results/transfer/checks.json")
    checks = j("results/checks.json")
    independent = j("results/independent_checks.json")
    near_check = j("results/near_validation_check.json")
    sens = read("results/sensitivity.csv")
    instability = read("results/instability.csv")
    runtime = j("results/runtime.json")
    probes = read("results/gradient_probes.csv")
    train_log = read("results/transfer/test_runs.csv")

    def p(s):
        return d.add_paragraph(s)

    def heading(s, level=1):
        d.add_heading(s, level)

    def new(s):
        d.add_heading(s,1).paragraph_format.page_break_before = True

    def table(headers, rows, widths, font=10, numeric=()):
        rows = [tuple(map(str, r)) for r in rows]
        recorded.append([tuple(headers), *rows])
        tb = d.add_table(rows=1, cols=len(headers))
        tb.autofit = False
        tb.style = "Table Grid"
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            line = OxmlElement(f"w:{edge}")
            for name, value in (("val","single"), ("sz","5"), ("color","CAD2DA")):
                line.set(qn(f"w:{name}"), value)
            borders.append(line)
        tb._tbl.tblPr.append(borders)
        for col, w in zip(tb.columns, widths):
            col.width = Cm(w)
        tb.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for i, original in enumerate([tuple(headers), *rows]):
            tr = tb.rows[0] if not i else tb.add_row()
            tr._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for k, (cell, value, w) in enumerate(zip(tr.cells, original, widths)):
                cell.width = Cm(w)
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                if i == 0 or i % 2 == 0:
                    cell_prop(cell, "shd", {"fill": "DDE9F2" if i == 0 else "F1F4F7"})
                cell_prop(cell,"tcMar",{})
                margin = cell._tc.get_or_add_tcPr().find(qn("w:tcMar"))
                for edge, size in (("top",55),("bottom",55),("left",85),("right",85)):
                    el = OxmlElement(f"w:{edge}")
                    el.set(qn("w:w"), str(size))
                    el.set(qn("w:type"),"dxa")
                    margin.append(el)
                para = cell.paragraphs[0]
                para.paragraph_format.space_before = Pt(0)
                para.paragraph_format.space_after = Pt(0)
                para.paragraph_format.line_spacing = 1.02
                if i == 0:
                    para.paragraph_format.keep_with_next = True
                if k in numeric:
                    para.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                run = para.add_run(value)
                run.font.size = Pt(font)
                run.bold = i == 0

        return tb

    def img(name, caption, width=16.0):
        figure = F / f"{name}.png"
        figures.append(figure)
        para = p("")
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = True
        para.paragraph_format.space_after = Pt(0)
        para.add_run().add_picture(str(figure), width=Cm(width))
        d.add_paragraph(caption, "Caption")

    uni = p("Финансовый университет при Правительстве Российской Федерации\nПрикладные задачи машинного обучения\nГруппа ПМ23-2, Москва, 2026")
    uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    d.add_heading("Лабораторная работа № 4\nМетоды оптимизации и стохастические процессы", 0)
    p("Индивидуальный эксперимент по релевантности и реранжированию на MIRACL-RU")
    p(f"По validation выбран {model}. На test его Macro-F1 составил {num(focal['mean'],4)}, "
      f"95% ДИ {interval(focal['low'],focal['high'],4)}. В парном переносе на LoRA-реранкер "
      f"Qwen2.5-0.5B-Instruct разность nDCG@5 относительно {baseline} составила "
      f"{pp(n['delta'])} п. п., 95% ДИ {interval(100*float(n['low']),100*float(n['high']),2,True)} п. п.")
    heading("1. Постановка и паспорт данных")
    p("ВКР посвящена дообучению малой языковой модели для многошагового взаимодействия с поисковыми инструментами. "
      "Реранкера можно использовать для упорядочивания свидетельств после вызова поиска. "
      "Гипотеза работы состоит в том, что выбор оптимизатора меняет сходимость и чувствительность к зависимым батчам, "
      "а выигрыш компактной модели может исчезнуть после переноса на Qwen.")
    s = passport["stats"]
    table(("Часть","Запросы","Пары","Класс 0","Класс 1","Доля 1"),
          [(k,integer(v["queries"]),integer(v["pairs"]),integer(v["classes"]["0"]),integer(v["classes"]["1"]),
            num(100*v["positive_fraction"],1)+" %") for k,v in sorted(s.items(), key=lambda x: ("train","validation","test").index(x[0]))],
          (3.15,2.4,2.6,2.7,2.7,2.05), numeric=range(1,6))
    p("Единица наблюдения — размеченная пара «запрос — пассаж Википедии». Метки 0 и 1 взяты из официальных "
      "qrels MIRACL-RU [14]. Источник текстов — локальное зеркало ЛР № 1 с закреплённой ревизией. "
      "Хэши тем, qrels, зеркала и подготовленного корпуса сверены. "
      "В паспорт включены распределения длин и число кандидатов на запрос.")
    table(("Часть","Запрос, медиана / P95","Пассаж 0, медиана / P95","Пассаж 1, медиана / P95"),
          [(k, *(f"{integer(vv['median'])} / {integer(vv['p95'])}" for vv in
                 (s[k]["query_words"],s[k]["passage_words"]["0"],s[k]["passage_words"]["1"])))
           for k in ("train","validation","test")], (3.1,4.15,4.15,4.2), numeric=(1,2,3))
    d.add_paragraph("Длины в словах. P95 — 95-й процентиль.", "Caption")

    new("2. Разбиение, выбор и источники случайности")
    e = passport["exclusions"]
    overlap = passport["history_overlap"]
    p(f"Из official train выделены 320 запросов validation, из official dev — 320 test. Порядок задан SHA-256 по ID "
      f"с фиксированной солью. Среди исходных qrels обнаружено {e['within_query_extra_same_text_ids']} дополнительных "
      f"ID текстовых дублей внутри запросов, конфликтных меток в таких группах — {e.get('conflicting_duplicate_text_groups',0)}. "
      f"После первичной фильтрации исключено {integer(e['ineligible_queries_after_local_dedup'])} запросов без обоих классов. "
      f"Для устранения пересечений удалено {integer(e['train_removed_cross_split_passage_pairs'])} пар train и "
      f"{integer(e['validation_removed_cross_split_passage_pairs'])} пар validation.")
    p("Нормализация NFKC, casefold и пробелов. Между частями нет общих ID, точных нормализованных запросов "
      "и пассажей. При Jaccard ≥ 0,8 по словам запроса или триграммам слов пассажа найдено "
      f"{data_audit['near_matches']['train:validation']['queries']} близких запроса между train и validation, "
      "совпадений с test — 0. Есть разные пассажи из общих статей (381 статья между train и test). "
      "Смысловые парафразы за рамками этой проверки. Оставлены запросы с обоими классами, что сужает область оценки.")
    p(f"Test отложен в текущем эксперименте. Он включает {overlap['lab1_test']['test']} запросов из test и "
      f"{overlap['lab1_application']['test']} из application ЛР № 1, {overlap['vkr_test']['test']} — из раздела test ВКР "
      f"и {overlap['vkr_one_search_december']['test']} — из декабрьского одношагового сравнения ВКР. "
      "Эти множества могут пересекаться. Результат относится к повторной оценке на известном benchmark.")
    heading("Единый бюджет и критерий выбора", 2)
    p("MLP 20 → 64 → 32 → 1, GELU, dropout 0,15. Признаки включают шесть сходств TF-IDF "
      "по словам/символам и представлениям текста, совпадения слов и префиксов, числа и длины. "
      "Словари, IDF и стандартизация рассчитаны на train. BCE взвешена по дисбалансу train. "
      "Macro-F1 усредняет F1 двух классов, порог по вероятности 0,5.")
    p("Каждая конфигурация получает 360 обновлений, батч 128 и косинусный график от LR до 0,1 LR. "
      "Weight decay равен 0,01, momentum равен 0,9. Для всех одинаковая сетка "
      "LR {0,0003, 0,001, 0,003, 0,01, 0,03, 0,1}, контроль validation через 60 шагов.")
    p("LR каждого метода выбирается по максимальному среднему финальному validation F1 при ≤1 сбое на 5 seed. "
      "Допуск до лидера — 0,003 F1. Затем минимизируются среднее число шагов до 0,53 с заменой недостижений на 420, "
      "SD, время и память. Сбой — NaN/Inf или падение финального validation F1 на 0,05 от максимума.")
    table(("Источник","Контроль"),
          [("Разбиение","Фиксированная соль и группировка по запросу."),
           ("Инициализация и dropout","Одинаковые seed 13, 29, 43, 61, 83. PyTorch deterministic."),
           ("Батчи и порядок","Общий NumPy RNG внутри пар методов. В stress смена режимов использует отдельный RNG."),
           ("Зависимость во времени","Даты событий отсутствуют. Устойчивое состояние создаёт зависимую последовательность батчей."),
           ("Оценка и оборудование","Режим eval, фиксированные пороги и пул. 95% интервалы учитывают seed или запросы, время зависит от среды.")],
          (4.1,12.4))

    new("3. Сравнение восьми оптимизаторов")
    p(f"В сетке завершены {integer(checks['main_grid_runs'])} запусков. На validation наибольшее среднее у "
      f"{best_val['method']} ({num(best_val['validation_mean'])}). По зафиксированному правилу выбран {model} "
      f"с LR {num(focal['lr'],4)}. Методы в допуске к лидеру — {', '.join(sel['shortlist'])}.")
    table(("Метод","LR","F1 val","F1 test","SD test","95% ДИ test"),
          [(r["method"],num(r["lr"],4),num(r["validation_mean"],4),num(r["mean"],4),num(r["sd"],4),
            interval(r["low"],r["high"],4)) for r in main],
          (2.65,2.15,2.15,2.15,2.05,5.25), numeric=range(1,6))
    d.add_paragraph("Средние и выборочный SD по пяти seed. 95% t-интервалы относятся к фиксированному test.", "Caption")
    table(("Метод","Порог, n/5","Шаг","До порога, с","360 шагов, с","RSS, МиБ","Тензоры, КиБ","Сбои"),
          [(r["method"],r["reached"]+"/5",integer(r["steps_to_target"]),num(r["seconds_to_target"],3),
            num(r["train_seconds"],3),num(r["rss_mib"],1),num(r["state_kib"],1),r["unstable"]+"/"+r["runs"]) for r in main],
          (2.35,1.9,1.35,2.25,2.3,1.9,2.65,1.8), numeric=range(1,8))
    d.add_paragraph("Порог проверяется на validation. Медианы шага и времени до порога рассчитаны по достигшим. "
                    "Время включает обновления и измерение градиента, оценивание вынесено из таймера. "
                    "RSS включает общие данные и накапливаемые логи. Для сопоставления памяти методов указан размер "
                    "тензоров параметров, градиентов и состояния оптимизатора.", "Caption")
    if model == "AdamW":
        control = next(r for r in main if r["method"] == baseline)
        delta, low, high = [-float(control[k]) for k in ("delta_adamw_mean","delta_adamw_high","delta_adamw_low")]
        comparison_name = baseline
    else:
        delta, low, high = [float(focal[k]) for k in ("delta_adamw_mean","delta_adamw_low","delta_adamw_high")]
        comparison_name = "AdamW"
    p(f"Наибольшее среднее на test у {best_test['method']} ({num(best_test['mean'])}). "
      f"Парная разность {model} − {comparison_name} составляет {pp(delta)} п. п. Macro-F1 "
      f"с 95% ДИ {interval(100*low,100*high,2,True)} п. п. "
      "Порог невысокий. Часть запусков проходит его уже при инициализации, это учитывается как шаг 0.")
    img("distributions","Рисунок 1. Точки пяти seed, средние и 95% t-интервалы на test.", 13.7)

    new("4. Сходимость и чувствительность")
    img("convergence","Рисунок 2. Validation Macro-F1 и обучающая BCE. Полоса F1 показывает минимум и максимум пяти seed.",14.0)
    with (R / "training_steps.csv").open(newline="", encoding="utf-8") as file:
        rms_lr = next(r["lr"] for r in main if r["method"] == "RMSprop")
        spike = max((r for r in csv.DictReader(file) if r["variant"] == "grid" and
                     r["method"] == "RMSprop" and r["lr"] == rms_lr and r["loss"]), key=lambda r: float(r["loss"]))
    p(f"Ранний всплеск RMSprop пришёлся на шаг {spike['step']} (seed {spike['seed']}). "
      f"BCE достигла {num(spike['loss'],1)}, норма градиента — {num(spike['grad_norm'],1)}. "
      "К шагу 60 Macro-F1 восстановился, и запуск прошёл критерий устойчивости.")
    img("sensitivity","Рисунок 3. Изменения validation Macro-F1 в п. п. относительно базовой настройки метода. "
        "Звёздочка означает хотя бы один неустойчивый запуск.",14.4)
    one = [r for r in sens if r["regime"] == "shuffle"]
    worst = min(one,key=lambda x: float(x["delta_mean"]))
    best = max(one,key=lambda x: float(x["delta_mean"]))
    names = {"lr_x_third":"LR ÷ 3","lr_x3":"LR × 3","batch_64":"батч 64","batch_256":"батч 256",
             "decay_0":"weight decay 0","decay_0.1":"weight decay 0,1"}
    p(f"Крупнейшее снижение при изменении одного параметра — {worst['method']}, {names[worst['variant']]}, "
      f"{pp(worst['delta_mean'])} п. п. Наибольшее среднее изменение вверх — {best['method']}, "
      f"{names[best['variant']]}, {pp(best['delta_mean'])} п. п. Смена размера батча при фиксированном числе "
      "обновлений меняет число предъявленных пар. Adam и AdamW используют разные механизмы затухания [9].")

    new("5. Зависимый порядок и шум градиента")
    p(f"Длинные пассажи содержат не менее {integer(runtime['median_train_passage_words'])} слов. "
      "Каждый стресс-батч содержит 15% или 85% длинных пассажей с округлением, выборка внутри групп с возвращением. "
      "В IID-смеси состояния независимы с вероятностью ½. В симметричной марковской цепи вероятность сохранения "
      "состояния 0,95, ожидаемая серия — 20 шагов. Старт равновероятный. Обычный контроль — перестановки train.")
    session = {(r["method"],r["variant"]):r for r in sens}
    iid, markov = (session[model, regime] for regime in ("iid_mixture","markov"))
    p(f"Для {model} фактическая доля длинных равна {num(iid['avg_long_share'])} в IID-смеси "
      f"и {num(markov['avg_long_share'])} в марковском режиме. Лаг-1 доли составил "
      f"{num(iid['avg_lag1'])} и {num(markov['avg_lag1'])} соответственно. "
      "Доли в отдельных траекториях могут различаться даже при одинаковом стационарном распределении.")
    table(("Метод","IID смесь − контроль, п. п.","Марков − IID, п. п.","95% ДИ Марков − IID, п. п."),
          [(m,pp(session[m,"iid_mixture"]["delta_mean"]),pp(session[m,"markov"]["delta_iid_mean"]),
            interval(float(session[m,"markov"]["delta_iid_low"])*100,float(session[m,"markov"]["delta_iid_high"])*100,2,True))
           for m in cfg["main"]["methods"]], (3.0,4.1,3.8,5.6), numeric=range(1,4))
    n_cover = sum(float(r["delta_iid_low"]) <= 0 <= float(r["delta_iid_high"]) for r in sens if r["variant"] == "markov")
    p(f"У {n_cover}/8 методов 95% интервалы разности «Марков − IID» включают ноль.")
    p("На шагах 0, 180 и 360 веса фиксировались. Для 24 батчей без dropout записывались векторы "
      "градиента BCE, след выборочной ковариации, квадрат нормы среднего, отношение шума к этому сигналу "
      "и лаг-1 центрированных векторов. Для IID из квадрата нормы среднего вычитали след, делённый на 24. "
      "Оценки зависимых режимов характеризуют наблюдавшиеся короткие окна.")
    def probe_mean(regime, name):
        return statistics.mean(float(r[name]) for r in probes
                               if r["method"] == model and r["regime"] == regime and r["step"] == "360")
    p(f"На шаге 360 у {model} след ковариации составляет {num(probe_mean('iid_mixture','trace_cov'),4)} "
      f"в IID-смеси и {num(probe_mean('markov','trace_cov'),4)} в марковском режиме. "
      f"Лаг-1 векторов равен {num(probe_mean('iid_mixture','vector_lag1'))} и "
      f"{num(probe_mean('markov','vector_lag1'))} соответственно. При высокой автокорреляции состава "
      "марковских батчей оценка лаг-1 градиента на шаге 360 отрицательна.")
    img("gradient_noise",f"Рисунок 4. Шум градиента для {model}. Полоса показывает диапазон по seed.",14.6)
    failures = Counter(r["reason"] for r in instability)
    p(f"Нестабильных запусков — {len(instability)}/{checks['complete_runs']}. "
      f"Падение F1 на ≥0,05 — {failures['validation_drop_ge_0.05']}, "
      f"NaN/Inf — {len(instability)-failures['validation_drop_ge_0.05']}. "
      "Журнал содержит параметры, шаги, нормы градиента и причину для диагностики.")

    new("6. Парный перенос на LoRA-реранкер")
    if model == opt["historical_baseline"]:
        p(f"Выбранный {model} совпал с оптимизатором ЛР № 1. Контрольная ветка — {baseline}, "
          "лучший из остальных методов по среднему финальному validation F1. "
          "Поправка к выбору контроля зафиксирована до итоговой оценки LoRA.")
    p("Из ЛР № 1 взята Qwen2.5-0.5B-Instruct с исходными весами. Модель сравнивает логиты токенов 1 и 0 "
      "в ответ на один и тот же промпт с запросом и пассажем. LoRA обучает q_proj и v_proj "
      "(r=8, α=16, 540 672 параметра). Общие настройки включают FP32, лимит 256 токенов, 64 обновления, "
      "батч 2, нулевой decay, клиппинг 1, постоянный LR. На каждый seed взято 64 train-запроса, "
      "по одной размеченной паре каждого класса на запрос. Инициализация и порядок предъявления пар общие.")
    p(f"Валидация переноса использует 48 запросов (484 пары) и два общих seed. "
      f"Одинаковая сетка LR от 0,00001 до 0,01 выбирается по nDCG@5. "
      f"Выбраны LR {num(opt['lr'][model],5)} для {model} и {num(opt['lr'][baseline],5)} для {baseline}. "
      f"На test — {integer(transfer_run['test_queries'])} запросов, {integer(transfer_run['test_pairs'])} пар "
      f"и пять общих seed. Усечено {num(100*transfer_run['truncated_pair_fraction'],1)}% пассажей.")
    table(("Метрика",model,baseline,"Δ, п. п.","95% ДИ Δ, п. п."),
          [(METRICS[r["metric"]],num(r["selected_mean"],4),num(r["baseline_mean"],4),pp(r["delta"]),
            interval(float(r["low"])*100,float(r["high"])*100,2,True)) for r in transfer],
          (3.35,2.65,2.65,2.55,5.3), numeric=range(1,5))
    p("nDCG@5 учитывает порядок первых пяти кандидатов, Recall@k — долю известных релевантных пассажей "
      "в первых k, MRR@10 — обратный ранг первого релевантного. Пулы кандидатов фиксированы и состоят из "
      "размеченных пар. При равном логите порядок задаёт docid. Парные 95% интервалы получены bootstrap "
      "по запросам и seed совместно, 5 000 повторов.")
    img("transfer","Рисунок 5. Парные разности метрик поиска на общем размеченном пуле.",14.6)
    rows = {m: [r for r in train_log if r["method"] == m] for m in (model, baseline)}
    def med(method, k):
        return statistics.median(float(r[k]) for r in rows[method])
    p(f"Медианы времени {model} / {baseline} — {num(med(model,'train_seconds'),1)} / "
      f"{num(med(baseline,'train_seconds'),1)} с, пик выделенной PyTorch VRAM — "
      f"{num(med(model,'peak_allocated_mib'),0)} / {num(med(baseline,'peak_allocated_mib'),0)} МиБ. "
      "Изменение качества измерено для реранжирования одного списка, без обучения политики поисковых шагов.")
    outcome = ("интервал включает ноль" if float(n["low"]) <= 0 <= float(n["high"]) else
               "интервал целиком выше нуля" if float(n["low"]) > 0 else "интервал целиком ниже нуля")
    heading("Вывод", 2)
    p(f"На компактной модели учитывались скорость достижения порога, качество validation и разброс по seed. "
      f"В переносе {outcome} для Δ nDCG@5. Это характеризует эффект при данном бюджете и на данном пуле "
      "кандидатов. Для вывода о многошаговом агенте требуется оценка его траекторий и ответов.")

    lit = read("literature.csv")
    new("7. Сравнительная матрица литературы")
    p("Отобраны 14 первичных работ по стохастической оптимизации, адаптивным методам, обобщению, "
      "шуму и постановке реранжирования. По каждой работе сопоставлены исходная постановка и применимость к эксперименту.")
    def matrix(first,last):
        table(("Источник","Постановка и результат","Как проверяем и где проходит граница"),
              [(f"[{i+1}] {lit[i]['source']}",lit[i]["contribution"],lit[i]["experiment"]) for i in range(first,last)],
              (3.25,6.45,6.8), font=10.4)
    matrix(0,7)
    heading("Исследовательский разрыв",2)
    p("Работы об ускорении, координатном масштабировании и марковском шуме рассматривают разные предпосылки. "
      "Они дают основания проверить, как одинаковый бюджет и зависимый порядок размеченных батчей влияют на "
      "сходимость на MIRACL-RU. Отдельный вопрос — сохраняется ли выбор на валидации при переходе от лексической "
      "модели к низкоранговому обновлению Qwen и смене метрики с Macro-F1 на nDCG@5.")

    new("Сравнительная матрица литературы, продолжение")
    matrix(7,len(lit))
    heading("Воспроизводимость",2)
    p(f"Повторная сборка дала совпадающие SHA-256 трёх разделов. Для всех {checks['deterministic_replays']} "
      "выбранных запусков компактной модели повторно получены идентичные веса. "
      f"Независимо проверены {independent['independently_scored_classifier_runs']} массивов классификации и "
      f"{integer(independent['independently_scored_transfer_query_seed_method_cells'])} результатов "
      "реранжирования по связкам метод–seed–запрос. Повтор LoRA дал максимальную абсолютную разницу "
      f"в оценках релевантности {num(transfer_run['replay_max_abs_score_error'],6)}.")
    p(f"При проверке чувствительности к близким запросам заново выполнено {near_check['repeated_runs']} запусков "
      f"с удалением {near_check['omitted_pairs']} validation-пар, входящих в два близких запроса. "
      f"После исключения выбран {near_check['clean_method']} с LR {num(near_check['clean_lr'],4)}. "
      f"Настройки совпали для {sum(v['clean_lr'] == v['original_lr'] for v in near_check['validation'].values())}/8 методов. "
      f"Пересечение исключённых запросов с validation переноса — {near_check['overlaps_transfer_validation']}.")
    p("Артефакты лежат в data/, results/ и figures/. Команды запуска и версии окружений приведены в README. "
      "Выбор LR и переносимый метод зафиксированы перед чтением соответствующих итоговых оценок. "
      "Официальный dev и пересечения с прежними экспериментами описаны в паспорте, вместе с ограничениями покрытия qrels.")

    new("Первичные источники")
    for i, entry in enumerate(lit,1):
        a = p(f"[{i}] {entry['source']}. ")
        hyperlink(a,entry["title"],entry["url"])
        a.add_run(f". {entry['venue'].rstrip('.')}.")
    d.save(PATH)
    return recorded, figures


def verify(recorded, figures):
    doc = Document(PATH)
    assert len(doc.tables) == len(recorded)
    actual = [[tuple(c.text for c in row.cells) for row in table.rows] for table in doc.tables]
    assert actual == recorded
    with zipfile.ZipFile(PATH) as file:
        embed = Counter(hashlib.sha256(file.read(n)).hexdigest() for n in file.namelist() if n.startswith("word/media/"))
    pngs = Counter(hashlib.sha256(f.read_bytes()).hexdigest() for f in figures)
    assert pngs == embed
    summary = dict(word_tables=len(actual), checked_cells=sum(len(row) for table in actual for row in table),
                   word_figures=len(figures), docx_sha256=hashlib.sha256(PATH.read_bytes()).hexdigest())
    (R / "word_checks.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    verify(*create())

