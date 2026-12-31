import io
import json
import re
import base64
import uuid
import zlib
import unicodedata
from datetime import datetime
from pathlib import Path
from difflib import SequenceMatcher

import pandas as pd
import pdfplumber
import plotly.express as px
import streamlit as st
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import pytesseract
import streamlit.components.v1 as components


st.set_page_config(page_title="Control comercial", page_icon="📊", layout="wide")

BASE = Path(__file__).resolve().parent
SAMPLE = BASE / "sample_data.json"
APP_DATA_VERSION = "nuevo-mes-en-blanco-v1"
browser_store = components.declare_component("control_comercial_browser_store", path=str(BASE / "browser_store"))

COLORS = {
    "No hay stock": "#d73027",
    "Falta stock": "#ef6548",
    "Va lento": "#f4a261",
    "Hay que venderlo": "#e9c46a",
    "Más rápido": "#277da1",
    "Va bien": "#43aa8b",
    "Meta cumplida": "#2a9d8f",
    "Revisar dato": "#7f8c8d",
    "Sin movimiento": "#adb5bd",
}

# Commercial budgets supplied for ZICO. They let an older profitability cut
# become a complete month-end snapshot without asking for the target again.
DEFAULT_MONTHLY_BUDGETS = {
    "2026-01": 334140.61,
    "2026-02": 311711.17,
    "2026-03": 325099.93,
    "2026-04": 331560.66,
    "2026-05": 339589.94,
    "2026-06": 387674.24,
    "2026-07": 396449.47,
    "2026-08": 370500.32,
    "2026-09": 392949.80,
    "2026-10": 436796.21,
    "2026-11": 379570.63,
    "2026-12": 399995.34,
}

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {background:#f5f8fb; border:1px solid #dce6ef; padding:16px; border-radius:12px;}
    .hero {background:linear-gradient(120deg,#16324f,#24557c);color:white;padding:20px 24px;border-radius:16px;margin-bottom:16px;}
    .hero h1 {margin:0;font-size:2rem;}
    .hero p {margin:.4rem 0 0;color:#dceaf5;}
    .action-card {padding:14px 16px;border-radius:12px;background:#fff;border:1px solid #e5e7eb;margin-bottom:9px;}
    .small {color:#667085;font-size:.88rem;}
    .close-title {background:linear-gradient(120deg,#173f5f,#20639b);color:white;padding:22px 26px;border-radius:18px;margin-bottom:14px;}
    .close-title h2 {margin:0;font-size:2rem;}
    .close-title p {margin:.45rem 0 0;color:#e9f4ff;font-size:1.05rem;}
    .close-card {padding:17px 18px;border-radius:16px;border:1px solid #dce6ef;background:white;min-height:125px;box-shadow:0 2px 8px rgba(20,50,80,.06);}
    .close-card .emoji {font-size:1.55rem;}
    .close-card .label {color:#52606d;font-size:.92rem;margin-top:5px;}
    .close-card .value {color:#172b4d;font-size:1.7rem;font-weight:750;margin-top:4px;white-space:nowrap;}
    .close-card .hint {color:#748094;font-size:.78rem;margin-top:5px;}
    .close-green {border-top:6px solid #43aa8b;}
    .close-red {border-top:6px solid #ef5350;}
    .close-blue {border-top:6px solid #277da1;}
    .close-yellow {border-top:6px solid #f4b942;}
    </style>
    """,
    unsafe_allow_html=True,
)


def norm_code(value):
    if pd.isna(value):
        return None
    match = re.search(r"\[(\d{8})\]", str(value))
    if match:
        return match.group(1)
    try:
        if float(value).is_integer():
            value = str(int(float(value)))
    except (ValueError, TypeError):
        pass
    digits = re.sub(r"\D", "", str(value))
    return digits.zfill(8) if digits else None


def number_local(value):
    value = str(value).strip()
    if "," in value:
        return float(value.replace(".", "").replace(",", "."))
    return float(value.replace(",", ""))


def canonical_order(value):
    """Comparable order key while preserving alphanumeric customer orders.

    Invoice PDFs sometimes leave extra text after ``OC:``. Prefer the first
    plausible numeric order number (allowing spaces/hyphens) so an invoice such
    as ``OC: 100 6243 97153`` matches the order parser's ``100624397153``.
    """
    raw = str(value or "").upper().strip()
    numeric = re.search(r"(?<!\d)((?:\d[ -]*){6,20})(?!\d)", raw)
    if numeric:
        digits = re.sub(r"\D", "", numeric.group(1))
        if len(digits) >= 6:
            return digits
    return re.sub(r"[^A-Z0-9]", "", raw)


def _normalize_product_text(value):
    value = str(value or "").upper()
    value = re.sub(r"[^A-Z0-9ÁÉÍÓÚÑ ]+", " ", value)
    value = re.sub(r"\bREF\b.*$", "", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def _product_catalog(forecast_df, stock_df):
    frames = []
    for source in (forecast_df, stock_df):
        if source is not None and not source.empty and {"code", "product"}.issubset(source.columns):
            frames.append(source[["code", "product"]].copy())
    if not frames:
        return pd.DataFrame(columns=["code", "product", "product_norm"])
    catalog = pd.concat(frames, ignore_index=True).dropna(subset=["code", "product"])
    catalog["code"] = catalog["code"].map(norm_code)
    catalog = catalog[catalog["code"].notna()].drop_duplicates("code")
    catalog["product_norm"] = catalog["product"].map(_normalize_product_text)
    return catalog.reset_index(drop=True)


def _best_product_match(name, catalog):
    target = _normalize_product_text(name)
    if not target or catalog.empty:
        return "", "", 0.0

    best_code, best_name, best_score = "", "", 0.0
    target_tokens = set(target.split())
    for row in catalog.itertuples(index=False):
        candidate = row.product_norm
        seq = SequenceMatcher(None, target, candidate).ratio()
        cand_tokens = set(candidate.split())
        overlap = len(target_tokens & cand_tokens) / max(len(target_tokens | cand_tokens), 1)
        contains = 1.0 if target in candidate or candidate in target else 0.0
        score = max(seq, (seq * 0.65 + overlap * 0.35), contains)
        if score > best_score:
            best_code, best_name, best_score = row.code, row.product, score
    return best_code, best_name, best_score


def read_coral_order_image(file, forecast_df, stock_df):
    """Read a simple Coral product/quantity table from a photo.

    The source image does not contain a customer SKU, so product descriptions
    are OCR'd and then matched against the forecast/stock product catalog.
    Every result remains editable before it is accepted as a weekly order.
    """
    image = Image.open(file).convert("L")
    image = ImageOps.autocontrast(image)
    image = image.resize((image.width * 2, image.height * 2))
    image = ImageEnhance.Contrast(image).enhance(1.7)
    image = image.filter(ImageFilter.SHARPEN)

    try:
        ocr = pytesseract.image_to_string(image, config="--psm 6")
    except Exception as exc:
        raise RuntimeError(f"No pude ejecutar OCR sobre la imagen: {exc}") from exc

    rows = []
    for raw in ocr.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if not line or "PRODUCTO" in line.upper() or "CANTIDAD" in line.upper():
            continue
        match = re.match(r"^(.*?)[\s|]+(\d{1,5})\s*$", line)
        if not match:
            continue
        product = match.group(1).strip(" |:-")
        qty = int(match.group(2))
        if not product or qty <= 0:
            continue
        rows.append((product, qty))

    if not rows:
        raise ValueError("No pude identificar filas PRODUCTO / CANTIDAD en la imagen. Pruebe con una foto más recta y nítida.")

    catalog = _product_catalog(forecast_df, stock_df)
    parsed = []
    for product, qty in rows:
        code, matched_name, score = _best_product_match(product, catalog)
        parsed.append({
            "Cliente": "Coral",
            "Producto leído": product,
            "Producto identificado": matched_name,
            "Cantidad": qty,
            "Código SKU": code if score >= 0.58 else "",
            "Coincidencia": score,
            "Revisión": "SKU identificado" if score >= 0.58 else "Revisar SKU",
        })

    result = pd.DataFrame(parsed)
    result = result.drop_duplicates(["Producto leído", "Cantidad"], keep="first")
    return result, ocr


def read_forecast(file):
    raw = pd.read_excel(file, sheet_name=0, header=None)
    simple_header = next(
        ((index, column) for index, row in raw.head(10).iterrows()
         for column in range(len(row) - 2)
         if [rosado_label(value) for value in row.iloc[column:column + 3]] == ["cod", "producto", "numeros"]),
        None,
    )
    if simple_header is not None:
        header_row, first_column = simple_header
        df = raw.iloc[header_row + 1:, first_column:first_column + 3].copy()
        df.columns = ["code", "product", "forecast"]
        df["handling_unit"] = pd.NA
    else:
        if raw.shape[1] < 4 or len(raw) < 4:
            raise ValueError("No encontré el formato de forecast. Usa COD, Producto y NUMEROS o el formato original de cuatro columnas.")
        df = raw.iloc[4:, :4].copy()
        df.columns = ["code", "product", "handling_unit", "forecast"]
    df["code"] = df["code"].map(norm_code)
    df = df[df["code"].notna()].copy()
    df["forecast"] = pd.to_numeric(df["forecast"], errors="coerce").fillna(0)
    df["handling_unit"] = pd.to_numeric(df["handling_unit"], errors="coerce")
    return df


def read_daily_forecast(file, first_year):
    raw = pd.read_excel(io.BytesIO(file.getvalue()), sheet_name=0)
    if list(raw.columns[:3]) != ["Código", "Producto", "UM plan"]:
        raise ValueError("El forecast diario debe comenzar con Código, Producto y UM plan.")
    dates = {}
    year, previous_month = first_year, None
    for column in raw.columns[3:]:
        match = re.fullmatch(r"[^\d]+?\s+(\d{1,2})/(\d{1,2})", str(column))
        if not match or str(column).casefold().startswith("cajas "):
            continue
        day, month = map(int, match.groups())
        if previous_month == 12 and month == 1:
            year += 1
        date = pd.Timestamp(year, month, day)
        if dates and date != next(reversed(dates)) + pd.Timedelta(days=1):
            raise ValueError("Las fechas del forecast diario deben ser consecutivas.")
        dates[date] = column
        previous_month = month
    if not dates:
        raise ValueError("No encontré columnas diarias de unidades.")
    return raw, dates


def aggregate_daily_forecast(raw, dates, month, sku_overrides):
    selected = {date: column for date, column in dates.items() if str(date.to_period("M")) == month}
    result = raw.iloc[:, :3].copy()
    result.columns = ["code", "product", "handling_unit"]
    result["forecast"] = raw[list(selected.values())].apply(pd.to_numeric, errors="raise").sum(axis=1)
    for row, code in sku_overrides.items():
        result.loc[row, "code"] = code or None
    result["code"] = result["code"].map(norm_code)
    result = result.loc[result["code"].notna() | result["forecast"].ne(0)].copy()
    result["forecast_start"] = min(selected).strftime("%Y-%m-%d")
    result["forecast_end"] = max(selected).strftime("%Y-%m-%d")
    return result


def read_stock(file):
    raw = pd.read_excel(file, sheet_name=0)
    raw.columns = ["product", "location", "lot", "available", "quantity", "expiry", "uom", "company"]
    raw["code"] = raw["product"].map(norm_code)
    raw = raw[raw["code"].notna()].copy()
    summary = raw[raw["location"].isna()].copy()
    detail = raw[raw["location"].notna()].copy()
    summary["available"] = pd.to_numeric(summary["available"], errors="coerce").fillna(0)
    summary["quantity"] = pd.to_numeric(summary["quantity"], errors="coerce").fillna(0)
    detail["expiry"] = pd.to_datetime(detail["expiry"], errors="coerce")
    expiry = detail.groupby("code", as_index=False)["expiry"].min()
    summary = summary[["code", "product", "available", "quantity"]].merge(expiry, on="code", how="left")
    return summary, detail


def read_pdf(file, audit=False):
    invoice_re = re.compile(r"No\.:\s*(\d{3}-\d{3}-\d{9})")
    issue_date_re = re.compile(r"(?:Fecha de emisi[oó]n:|Issue Date:)\s*(\d{2}/\d{2}/\d{4})", re.I)
    auth_date_re = re.compile(r"(?:N[uú]mero de autorizaci[oó]n:|Authorization No\.:)\s*\n?(\d{8})", re.I)
    spanish = re.compile(r"^(\d{7,8})\s+.*?\s([\d.]+,\d{4})\s+([\d.]+,\d{5})\s+.*?\$\s*([\d.]+,\d{2})$")
    english = re.compile(r"^(\d{7,8})\s+.*?\s([\d,]+\.\d{4})\s+([\d,]+\.\d{5})\s+.*?\$\s*([\d,]+\.\d{2})$")
    # Capture only the order token after OC instead of the whole remainder
    # of the line. The previous expression could turn trailing labels/text into
    # part of the order key and make every Fill Rate match fail silently.
    purchase_order_re = re.compile(
        r"\bOC(?:[ \t]+(?:GYE|UIO))?[ \t]*:\s*((?:\d[ -]*){6,20}|[A-Z0-9][A-Z0-9._/-]{4,30})",
        re.I,
    )
    records, invoice, date, customer, order_by_invoice = [], None, None, "", {}
    document, documents = None, []
    source = io.BytesIO(file.getvalue()) if hasattr(file, "getvalue") else file
    with pdfplumber.open(source) as pdf:
        for page_no, page in enumerate(pdf.pages, 1):
            text = page.extract_text() or ""
            inv = invoice_re.search(text)
            if inv:
                date = None
                invoice = inv.group(1)
                issued = issue_date_re.search(text)
                auth = auth_date_re.search(text)
                if issued:
                    date = datetime.strptime(issued.group(1), "%d/%m/%Y")
                elif auth:
                    date = datetime.strptime(auth.group(1), "%d%m%Y")
                lines = text.splitlines()
                customer = ""
                for idx, line in enumerate(lines):
                    if ("Nombres y apellidos:" in line or "Partner:" in line) and idx + 1 < len(lines):
                        customer = re.split(r"\s+(?:Fecha de vencimiento:|Due Date:)", lines[idx + 1])[0].strip()
                        break
                if audit:
                    header, _, buyer = re.split(r"(Nombres y apellidos:|Partner:)", text, maxsplit=1, flags=re.I) if re.search(r"Nombres y apellidos:|Partner:", text, re.I) else (text, "", "")
                    issuer_tax = re.search(r"\bRUC\s*:\s*(\d{13})\b", header, re.I)
                    buyer_tax = re.search(r"\b(?:RUC|C[EÉ]DULA|IDENTIFICACI[ÓO]N)\s*:\s*(\d{13}|\d{10})\b", buyer, re.I)
                    kind = "Nota de crédito" if re.search(r"(?mi)^\s*(?:NOTA DE CR[EÉ]DITO|CREDIT NOTE)\s*$", header) else "Factura" if re.search(r"(?mi)^\s*(?:FACTURA|INVOICE)\s*$", header) else ""
                    document = {
                        "invoice": invoice, "customer": customer, "kind": kind,
                        "company": "ZICO" if issuer_tax and issuer_tax[1] == "1792651948001" else "",
                        "buyer_tax": buyer_tax[1] if buyer_tax else "",
                        "expected_net": None, "purchase_order": "", "start_page": page_no,
                        "voided": False,
                        "lines": [],
                    }
                    documents.append(document)
            if invoice:
                order_match = purchase_order_re.search(text)
                if order_match:
                    order_by_invoice[invoice] = canonical_order(order_match.group(1))
                    if document is not None:
                        document["purchase_order"] = order_by_invoice[invoice]
            if document is not None:
                if re.search(r"(?mi)^\s*(?:ANULAD[AO]|CANCELAD[AO]|BORRADOR|DRAFT|VOID)\s*$", text):
                    document["voided"] = True
                subtotal = re.search(r"(?:Subtotal sin impuestos|Subtotal Without Taxes)\s*\$\s*([\d.,]+)", text, re.I)
                if subtotal:
                    document["expected_net"] = rosado_amount(subtotal[1])
            for raw in text.splitlines():
                match = spanish.match(raw.strip()) or english.match(raw.strip())
                if not match or not invoice or not date:
                    continue
                qty, price, net = map(number_local, match.groups()[1:])
                record = {"invoice": invoice, "date": date, "week": min((date.day - 1) // 7 + 1, 5), "customer": customer, "code": match.group(1).zfill(8), "quantity": qty, "unit_price": price, "net_sales": net, "pdf_page": page_no}
                records.append(record)
                if document is not None:
                    document["lines"].append(record)
    if audit:
        return documents
    result = pd.DataFrame(records)
    if not result.empty:
        result["purchase_order"] = result["invoice"].map(order_by_invoice).fillna("")
    return result


def read_invoice_pdfs(files):
    """Read one or many invoice PDFs as a single upload batch."""
    frames = []
    for source_index, file in enumerate(files or []):
        frame = read_pdf(file)
        if not frame.empty:
            frame["_upload_file_index"] = source_index
            frames.append(frame)
    if not frames:
        return pd.DataFrame()

    result = pd.concat(frames, ignore_index=True)
    # If the same invoice appears in two selected PDFs, keep the complete copy
    # from the first PDF. Multiple pages of that invoice inside that PDF remain.
    first_source = result.groupby("invoice")["_upload_file_index"].transform("min")
    result = result[result["_upload_file_index"].eq(first_source)].copy()
    return result.drop(columns="_upload_file_index")


def merge_new_invoices(existing, uploaded):
    """Append only invoice numbers that have not already been saved."""
    existing = existing.copy()
    uploaded = uploaded.copy()
    if uploaded.empty:
        return existing, uploaded, [], 0

    uploaded["invoice"] = uploaded["invoice"].astype(str).str.strip()
    if existing.empty:
        accepted = uploaded
        repeated_ids = []
    else:
        existing["invoice"] = existing["invoice"].astype(str).str.strip()
        existing_ids = set(existing["invoice"].dropna()) - {"", "nan", "None"}
        uploaded_ids = set(uploaded["invoice"].dropna()) - {"", "nan", "None"}
        repeated_ids = sorted(uploaded_ids & existing_ids)

        # A repeated copy may include an OC that was missing in the saved copy.
        # Enrich that field without adding its sales lines again.
        if repeated_ids and "purchase_order" in uploaded.columns:
            order_map = (
                uploaded.loc[
                    uploaded["invoice"].isin(repeated_ids)
                    & uploaded["purchase_order"].fillna("").astype(str).str.strip().ne("")
                ]
                .drop_duplicates("invoice")
                .set_index("invoice")["purchase_order"]
            )
            if "purchase_order" not in existing.columns:
                existing["purchase_order"] = ""
            missing_order = existing["purchase_order"].fillna("").astype(str).str.strip().eq("")
            existing.loc[missing_order, "purchase_order"] = existing.loc[missing_order, "invoice"].map(order_map).fillna("")

        accepted = uploaded[~uploaded["invoice"].isin(existing_ids)].copy()

    line_key = [column for column in ["invoice", "date", "code", "quantity", "net_sales", "pdf_page"] if column in accepted.columns]
    duplicate_upload_lines = int(accepted.duplicated(line_key).sum()) if line_key else 0
    if line_key:
        accepted = accepted.drop_duplicates(line_key, keep="first")
    combined = pd.concat([existing, accepted], ignore_index=True)
    return combined, accepted, repeated_ids, duplicate_upload_lines


def profit_sku(value):
    """Normalize profitability SKUs without turning EXP codes into national SKUs."""
    if pd.isna(value):
        return None
    raw = str(value).strip().upper()
    bracketed = re.search(r"\[([^\]]+)\]", raw)
    if bracketed:
        raw = bracketed.group(1)
    compact = re.sub(r"[^A-Z0-9]", "", raw)
    if not compact:
        return None
    return compact.zfill(8) if compact.isdigit() and len(compact) <= 8 else compact


def _plain_header(value):
    text = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def read_account_move_close(file):
    """Read an Odoo account.move export as month-close invoice headers."""
    raw = pd.read_excel(file)
    columns = {_plain_header(column): column for column in raw.columns}

    def find(*terms):
        return next((original for normalized, original in columns.items() if all(term in normalized for term in terms)), None)

    date_col = find("fecha", "factura")
    number_col = find("numero")
    state_col = columns.get("estado") or find("estado")
    base_col = find("base", "imponible", "firmado")
    customer_col = find("nombre", "empresa", "mostrar", "factura")
    missing = [label for label, value in [
        ("Fecha de factura", date_col), ("Número", number_col), ("Estado", state_col),
        ("Base imponible firmado", base_col), ("Cliente", customer_col),
    ] if value is None]
    if missing:
        raise ValueError("Faltan columnas del reporte de asientos: " + ", ".join(missing))

    working = raw[[date_col, number_col, state_col, base_col, customer_col]].copy()
    working.columns = ["date", "invoice", "state", "net_sales", "customer"]
    working["date"] = pd.to_datetime(working["date"], errors="coerce")
    working["net_sales"] = pd.to_numeric(working["net_sales"], errors="coerce")
    working["invoice"] = working["invoice"].fillna("").astype(str).str.strip()
    working["customer"] = working["customer"].fillna("Cliente sin identificar").astype(str).str.strip()
    working["state_key"] = working["state"].map(_plain_header)
    working = working[working["date"].notna() & working["net_sales"].notna() & working["invoice"].ne("")].copy()
    if working.empty:
        raise ValueError("El archivo no contiene asientos con fecha, número y base imponible válidos.")

    months = sorted(working["date"].dt.to_period("M").astype(str).unique())
    if len(months) != 1:
        raise ValueError("El archivo debe contener un solo mes. Se encontraron: " + ", ".join(months))

    cancelled = working[working["state_key"].str.contains("cancel", na=False)].copy()
    published = working[working["state_key"].isin(["publicado", "posted"])].copy()
    if published.empty:
        raise ValueError("No encontré documentos con estado Publicado.")

    dislub = published["customer"].map(_plain_header).eq("dislub cia ltda")
    commercial = published[~dislub].copy()
    commercial["document_type"] = commercial.apply(
        lambda row: "Nota de crédito" if float(row["net_sales"]) < 0 or "nota" in _plain_header(row["invoice"]) else "Factura",
        axis=1,
    )
    commercial["invoice_type"] = commercial["invoice"].map(
        lambda value: "Exportación" if "001-901-" in value else "Nacional" if "001-100-" in value else "Otra"
    )
    commercial["code"] = "SIN-DETALLE"
    commercial["product"] = "Archivo de asientos (sin detalle por producto)"
    commercial["quantity"] = 0.0
    commercial.loc[commercial["document_type"].eq("Nota de crédito"), "net_sales"] = -commercial.loc[
        commercial["document_type"].eq("Nota de crédito"), "net_sales"
    ].abs()
    lines = commercial[[
        "date", "invoice", "customer", "code", "product", "quantity", "net_sales", "document_type", "invoice_type"
    ]].reset_index(drop=True)
    summary = {
        "month": months[0],
        "published": int(len(published)),
        "commercial": int(len(commercial)),
        "cancelled": int(len(cancelled)),
        "excluded_dislub": float(published.loc[dislub, "net_sales"].sum()),
        "commercial_total": float(lines["net_sales"].sum()),
        "date_min": working["date"].min(),
        "date_max": working["date"].max(),
    }
    return lines, summary


def read_dislub_account_move(file):
    """Validate one DISLUB account.move export and summarize its month."""
    file_name = str(getattr(file, "name", "")).lower()
    raw = pd.read_csv(file) if file_name.endswith(".csv") else pd.read_excel(file)
    columns = {_plain_header(column): column for column in raw.columns}

    def find(*terms):
        return next((original for normalized, original in columns.items() if all(term in normalized for term in terms)), None)

    date_col = find("fecha", "factura")
    number_col = find("numero")
    state_col = columns.get("estado") or find("estado")
    base_col = find("base", "imponible", "firmado")
    customer_col = find("nombre", "empresa", "mostrar", "factura")
    missing = [label for label, value in [
        ("Fecha de factura", date_col), ("Número", number_col), ("Estado", state_col),
        ("Base imponible firmado", base_col), ("Cliente", customer_col),
    ] if value is None]
    if missing:
        raise ValueError("Faltan columnas: " + ", ".join(missing))

    data = raw[[date_col, number_col, state_col, base_col, customer_col]].copy()
    data.columns = ["date", "invoice", "state", "amount", "customer"]
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    data["customer"] = data["customer"].fillna("Cliente sin identificar").astype(str).str.strip()
    data["state_key"] = data["state"].map(_plain_header)
    data = data[data["date"].notna() & data["amount"].notna()].copy()
    if data.empty:
        raise ValueError("El archivo no contiene facturas válidas.")
    months = sorted(data["date"].dt.to_period("M").astype(str).unique())
    if len(months) != 1:
        raise ValueError("Cada archivo debe contener un solo mes. Se encontraron: " + ", ".join(months))

    cancelled_mask = data["state_key"].str.contains("cancel", na=False)
    published = data[data["state_key"].isin(["publicado", "posted"])].copy()
    if published.empty:
        raise ValueError("No se encontraron documentos publicados.")
    billed = float(published.loc[published["amount"].ge(0), "amount"].sum())
    credits = float(published.loc[published["amount"].lt(0), "amount"].abs().sum())
    clients = (
        published.groupby("customer", as_index=False)["amount"].sum()
        .rename(columns={"customer": "Cliente", "amount": "Venta"})
        .sort_values("Venta", ascending=False)
    )
    return {
        "month": months[0],
        "date_min": data["date"].min(),
        "date_max": data["date"].max(),
        "published": int(len(published)),
        "cancelled": int(cancelled_mask.sum()),
        "cancelled_amount": float(data.loc[cancelled_mask, "amount"].abs().sum()),
        "billed": billed,
        "credits": credits,
        "net_sales": billed - credits,
        "clients": clients,
    }


def read_profitability_costs(file):
    raw = pd.read_excel(file, dtype=str)
    columns = {_plain_header(column): column for column in raw.columns}

    def find(*terms):
        return next((original for normalized, original in columns.items() if all(term in normalized for term in terms)), None)

    code_col = find("referencia", "interna") or find("sku") or find("codigo")
    name_col = find("nombre") or find("producto")
    cost_col = find("costo") or find("coste")
    uom_col = find("unidad", "medida") or find("udm")
    missing = [label for label, value in [("Referencia Interna", code_col), ("Nombre", name_col), ("Costo", cost_col), ("Unidad de Medida", uom_col)] if value is None]
    if missing:
        raise ValueError("Faltan columnas en costos: " + ", ".join(missing))
    result = raw[[code_col, name_col, cost_col, uom_col]].copy()
    result.columns = ["code", "cost_product", "unit_cost", "uom"]
    result["code"] = result["code"].map(profit_sku)
    result["unit_cost"] = result["unit_cost"].map(lambda value: number_local(value) if pd.notna(value) and str(value).strip() else pd.NA)
    return result[result["code"].notna()].reset_index(drop=True)


def read_profitability_pdfs(files):
    invoice_re = re.compile(r"No\.:\s*(\d{3}-\d{3}-\d{9})")
    issue_date_re = re.compile(r"(?:Fecha de emisi[oó]n:|Issue Date:)\s*(\d{2}/\d{2}/\d{4})", re.I)
    auth_date_re = re.compile(r"(?:N[uú]mero de autorizaci[oó]n:|Authorization No\.:)\s*\n?(\d{8})", re.I)
    spanish = re.compile(r"^(\d{8}|EXP[A-Z0-9._/-]*)\s+(.*?)\s+([\d.]+,\d{4})\s+([\d.]+,\d{5})\s+.*?\$\s*([\d.]+,\d{2})$")
    english = re.compile(r"^(\d{8}|EXP[A-Z0-9._/-]*)\s+(.*?)\s+([\d,]+\.\d{4})\s+([\d,]+\.\d{5})\s+.*?\$\s*([\d,]+\.\d{2})$", re.I)
    rows = []
    for file in files or []:
        source = io.BytesIO(file.getvalue()) if hasattr(file, "getvalue") else file
        with pdfplumber.open(source) as pdf:
            invoice, date, customer, credit = None, None, "", False
            for page_no, page in enumerate(pdf.pages, 1):
                text = page.extract_text() or ""
                found = invoice_re.search(text)
                if found:
                    invoice = found.group(1)
                    credit = bool(re.search(r"NOTA\s+DE\s+CR[EÉ]DITO|CREDIT\s+NOTE", text, re.I))
                    issued, auth = issue_date_re.search(text), auth_date_re.search(text)
                    date = datetime.strptime(issued.group(1), "%d/%m/%Y") if issued else datetime.strptime(auth.group(1), "%d%m%Y") if auth else None
                    lines = text.splitlines()
                    for idx, line in enumerate(lines):
                        if ("Nombres y apellidos:" in line or "Partner:" in line) and idx + 1 < len(lines):
                            customer = re.split(r"\s+(?:Fecha de vencimiento:|Due Date:)", lines[idx + 1])[0].strip()
                            break
                page_lines = text.splitlines()
                for line_no, raw_line in enumerate(page_lines, 1):
                    match = spanish.match(raw_line.strip()) or english.match(raw_line.strip())
                    if not match or not invoice or not date:
                        continue
                    code, product, qty_raw, price_raw, net_raw = match.groups()
                    barcode = ""
                    # DISLUB invoices print the EAN on the line immediately
                    # after the short product description. It is the reliable
                    # identifier when several yogurts share a similar name.
                    for following_line in page_lines[line_no:line_no + 3]:
                        barcode_match = re.match(r"^\s*(\d{13})\b", following_line)
                        if barcode_match:
                            barcode = barcode_match.group(1)
                            break
                    qty, price, net = number_local(qty_raw), number_local(price_raw), number_local(net_raw)
                    sign = -1 if credit else 1
                    gross = abs(qty * price)
                    discount = max(0.0, (1 - abs(net) / gross) * 100) if gross else 0.0
                    rows.append({
                        "date": pd.Timestamp(date), "invoice": invoice, "customer": customer or "Cliente sin identificar",
                        "code": profit_sku(code), "product": product.strip(), "barcode": barcode,
                        "quantity": sign * abs(qty),
                        "unit_price": price, "discount_pct": discount, "net_sales": sign * abs(net),
                        "document_type": "Nota de crédito" if credit else "Factura", "pdf_page": page_no,
                        "line_no": line_no, "invoice_type": "Exportación" if invoice.startswith("001-901-") else "Nacional" if invoice.startswith("001-100-") else "Otra",
                        "source_file": getattr(file, "name", "archivo.pdf"),
                    })
    return pd.DataFrame(rows)


def blank_profit_store():
    return {"months": {}}


def pack_profit_store(store):
    months = {}
    for key, value in store.get("months", {}).items():
        months[key] = {
            "invoices": value.get("invoices", pd.DataFrame()).to_json(orient="records", date_format="iso"),
            "costs": value.get("costs", pd.DataFrame()).to_json(orient="records", date_format="iso"),
        }
    raw = json.dumps({"version": 1, "months": months}).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def unpack_profit_store(encoded):
    if not isinstance(encoded, str) or len(encoded) > 20_000_000:
        raise ValueError("Copia de rentabilidad inválida")
    raw = zlib.decompress(base64.b64decode(encoded, validate=True))
    if len(raw) > 30_000_000:
        raise ValueError("Copia de rentabilidad demasiado grande")
    payload = json.loads(raw)
    if payload.get("version") != 1:
        raise ValueError("Versión de rentabilidad no compatible")
    store = blank_profit_store()
    for key, value in payload.get("months", {}).items():
        invoices = pd.read_json(io.StringIO(value.get("invoices", "[]")), orient="records", dtype={"code": str}, convert_dates=False)
        costs = pd.read_json(io.StringIO(value.get("costs", "[]")), orient="records", dtype={"code": str}, convert_dates=False)
        if "date" in invoices:
            invoices["date"] = pd.to_datetime(invoices["date"], errors="coerce")
        store["months"][key] = {"invoices": invoices, "costs": costs}
    return store


def blank_close_store():
    return {"months": {}}


def pack_close_store(store):
    raw = json.dumps({"version": 1, "months": store.get("months", {})}, ensure_ascii=False).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def unpack_close_store(encoded):
    if not isinstance(encoded, str) or len(encoded) > 5_000_000:
        raise ValueError("Histórico de cierres inválido")
    raw = zlib.decompress(base64.b64decode(encoded, validate=True))
    if len(raw) > 10_000_000:
        raise ValueError("Histórico de cierres demasiado grande")
    payload = json.loads(raw)
    if payload.get("version") != 1:
        raise ValueError("Versión del cierre no compatible")
    return {"months": payload.get("months", {})}


def build_close_snapshot(month_key, budget, invoice_lines, cost_lines=None):
    """Create a small, frozen month summary from profitability data."""
    invoices = invoice_lines.copy()
    if invoices.empty:
        return None
    invoices["date"] = pd.to_datetime(invoices["date"], errors="coerce")
    invoices = invoices[invoices["date"].dt.to_period("M") == pd.Period(month_key, freq="M")].copy()
    if invoices.empty:
        return None

    if "document_type" not in invoices:
        invoices["document_type"] = "Factura"
    if "product" not in invoices:
        invoices["product"] = invoices["code"].astype(str)
    if "customer" not in invoices:
        invoices["customer"] = "Cliente sin identificar"
    if "invoice_type" not in invoices:
        invoices["invoice_type"] = invoices["invoice"].astype(str).map(
            lambda value: "Exportación" if value.startswith("001-901-") else "Nacional" if value.startswith("001-100-") else "Otra"
        )
    invoices["net_sales"] = pd.to_numeric(invoices["net_sales"], errors="coerce").fillna(0)
    invoices["quantity"] = pd.to_numeric(invoices.get("quantity", 0), errors="coerce").fillna(0)
    is_credit = invoices["document_type"].astype(str).str.contains("crédito|credit", case=False, regex=True, na=False) | invoices["net_sales"].lt(0)
    billed = float(invoices.loc[~is_credit, "net_sales"].clip(lower=0).sum())
    credits = float(invoices.loc[is_credit, "net_sales"].abs().sum())
    net_sales = billed - credits

    channel = invoices.groupby("invoice_type")["net_sales"].sum().to_dict()
    national = float(channel.get("Nacional", 0))
    exports = float(channel.get("Exportación", 0))
    other = float(channel.get("Otra", 0))

    cost_total = profit_total = 0.0
    margin = None
    critical_skus = loss_skus = 0
    cost_coverage = 0.0
    valid_profit = pd.DataFrame()
    if cost_lines is not None and not cost_lines.empty:
        calculated = profitability_lines(invoices, cost_lines)
        valid_profit = calculated[calculated["unit_cost"].notna() & calculated["unit_cost"].gt(0)].copy()
        total_codes = calculated["code"].nunique()
        valid_codes = valid_profit["code"].nunique()
        cost_coverage = valid_codes / total_codes if total_codes else 0.0
        cost_total = float(valid_profit["cost_of_sales"].sum())
        profit_total = float(valid_profit["gross_profit"].sum())
        valid_net = float(valid_profit["net_sales"].sum())
        margin = profit_total / valid_net if valid_net else None
        sku_profit = valid_profit.groupby(["code", "invoice_type"], as_index=False).agg(
            product=("product", "first"), Venta=("net_sales", "sum"),
            Costo=("cost_of_sales", "sum"), Utilidad=("gross_profit", "sum"),
        )
        sku_profit["Margen"] = sku_profit["Utilidad"] / sku_profit["Venta"].replace(0, pd.NA)
        critical_skus = int(((sku_profit["Margen"] >= 0) & (sku_profit["Margen"] <= .15)).sum())
        loss_skus = int((sku_profit["Margen"] < 0).sum())

    # Sales and product comparisons must include every invoiced line. Cost
    # coverage only affects profitability metrics, never whether a SKU appears.
    top_source = invoices
    customer_top = (
        top_source.groupby("customer", as_index=False)["net_sales"].sum()
        .nlargest(6, "net_sales").rename(columns={"customer": "name", "net_sales": "value"})
    )
    product_detail = top_source.groupby("code", as_index=False).agg(
        name=("product", "first"),
        value=("net_sales", "sum"),
        units=("quantity", "sum"),
    )
    product_top = product_detail.nlargest(6, "value")
    return {
        "month": month_key,
        "saved_at": pd.Timestamp.now().isoformat(),
        "budget": float(budget or 0),
        "billed": billed,
        "credits": credits,
        "net_sales": net_sales,
        "national": national,
        "exports": exports,
        "other": other,
        "cost": cost_total,
        "profit": profit_total,
        "margin": margin,
        "critical_skus": critical_skus,
        "loss_skus": loss_skus,
        "cost_coverage": cost_coverage,
        "invoice_count": int(invoices["invoice"].nunique()),
        "top_customers": customer_top.to_dict("records"),
        "top_products": product_top.to_dict("records"),
        "products": product_detail.sort_values("value", ascending=False).to_dict("records"),
        "has_profitability": not valid_profit.empty,
        "has_credit_classification": "document_type" in invoice_lines.columns,
    }


def profitability_lines(invoices, costs):
    clean_costs = costs.drop_duplicates("code", keep=False).copy()
    result = invoices.merge(clean_costs[["code", "cost_product", "unit_cost", "uom"]], on="code", how="left")
    complete_name = result["cost_product"].fillna("").astype(str).str.strip()
    result["product"] = complete_name.where(complete_name.ne(""), result["product"])
    def commercial_customer(value):
        original = str(value or "Cliente sin identificar").strip()
        normalized = _plain_header(original).upper()
        if "DISLUB" in normalized or "EL PINO" in normalized:
            return "DISLUB / EL PINO"
        if "FAVORITA" in normalized:
            return "CORPORACIÓN FAVORITA"
        if "ROSADO" in normalized:
            return "CORPORACIÓN EL ROSADO"
        if re.search(r"\bTIA\b", normalized):
            return "TÍA"
        if "GERARDO ORTIZ" in normalized or "CORAL" in normalized:
            return "CORAL / GERARDO ORTIZ"
        return original
    result["customer"] = result["customer"].map(commercial_customer)
    for column in ["quantity", "unit_price", "net_sales", "unit_cost"]:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    result["cost_of_sales"] = result["quantity"] * result["unit_cost"]
    result["gross_profit"] = result["net_sales"] - result["cost_of_sales"]
    result["gross_margin"] = result["gross_profit"] / result["net_sales"].replace(0, pd.NA)
    result["real_avg_price"] = result["net_sales"] / result["quantity"].replace(0, pd.NA)
    result["gross_before_discount"] = result["quantity"] * result["unit_price"]
    result["discount_amount"] = result["gross_before_discount"] - result["net_sales"]
    return result


def sample_frames():
    data = json.loads(SAMPLE.read_text(encoding="utf-8"))
    forecast = pd.DataFrame(data["forecast"])[["code", "product", "handling_unit", "forecast_units"]].rename(columns={"forecast_units": "forecast"})
    stock_summary = pd.DataFrame(data["stock_summary"])
    lots = pd.DataFrame(data["stock_lots"])
    stock_summary["expiry"] = stock_summary["code"].map(pd.DataFrame(data["stock_lots"]).groupby("code")["expiry"].min())
    invoices = pd.DataFrame(data["invoice_lines"]).rename(columns={"net_amount": "net_sales", "page": "pdf_page"})
    invoices["date"] = pd.to_datetime(invoices["date"])
    return forecast, stock_summary, lots, invoices, pd.Timestamp(data["as_of"])


def blank_bundle():
    return {
        "forecast": pd.DataFrame(columns=["code", "product", "handling_unit", "forecast"]),
        "stock": pd.DataFrame(columns=["code", "product", "available", "quantity", "expiry"]),
        "lots": pd.DataFrame(columns=["code", "product", "location", "lot", "available", "quantity", "expiry", "uom", "company"]),
        "invoices": pd.DataFrame(columns=["invoice", "date", "week", "customer", "code", "quantity", "unit_price", "net_sales", "pdf_page", "purchase_order"]),
        "fill_rate_invoices": pd.DataFrame(columns=["invoice", "date", "week", "customer", "code", "quantity", "unit_price", "net_sales", "pdf_page", "purchase_order"]),
        "orders": pd.DataFrame(columns=["Cliente", "Orden", "Fecha pedido", "Fecha inicio", "Fecha límite", "Producto en pedido", "Referencia cliente", "Cajas", "Unidades por caja", "Unidades pedidas", "Código SKU", "Archivo", "Revisión"]),
        "weekly_order": pd.DataFrame(columns=["code", "ordered"]),
        "cutoff": pd.NaT,
    }


def pack_bundle(bundle):
    data = {
        "version": 5,
        "tables": {name: bundle.get(name, blank_bundle()[name]).to_json(orient="records", date_format="iso") for name in ["forecast", "stock", "lots", "invoices", "fill_rate_invoices", "orders", "weekly_order"]},
        "cutoff": None if pd.isna(bundle["cutoff"]) else pd.Timestamp(bundle["cutoff"]).isoformat(),
        "fill_rate_use_commercial_invoices": bundle.get("fill_rate_use_commercial_invoices", True),
        "fill_rate_excluded_orders": bundle.get("fill_rate_excluded_orders"),
    }
    return base64.b64encode(zlib.compress(json.dumps(data).encode("utf-8"), level=9)).decode("ascii")


def unpack_bundle(encoded):
    if not isinstance(encoded, str) or len(encoded) > 20_000_000:
        raise ValueError("Copia guardada inválida o demasiado grande")
    inflater = zlib.decompressobj()
    raw = inflater.decompress(base64.b64decode(encoded, validate=True), 30_000_001)
    if len(raw) > 30_000_000 or inflater.unconsumed_tail or not inflater.eof:
        raise ValueError("Copia guardada demasiado grande o dañada")
    data = json.loads(raw)
    if data.get("version") not in [1, 2, 3, 4, 5]:
        raise ValueError("Versión de copia no compatible")
    bundle = blank_bundle()
    bundle["fill_rate_use_commercial_invoices"] = data.get("fill_rate_use_commercial_invoices", True)
    bundle["fill_rate_excluded_orders"] = data.get("fill_rate_excluded_orders")
    if bundle["fill_rate_excluded_orders"] == [] and data.get("version") < 5:
        bundle["fill_rate_excluded_orders"] = None
    for name in ["forecast", "stock", "lots", "invoices", "fill_rate_invoices", "orders", "weekly_order"]:
        if name in data["tables"]:
            bundle[name] = pd.read_json(io.StringIO(data["tables"][name]), orient="records", dtype={"code": str}, convert_dates=False)
    for name, column in [("stock", "expiry"), ("lots", "expiry"), ("invoices", "date"), ("fill_rate_invoices", "date"), ("orders", "Fecha pedido"), ("orders", "Fecha inicio"), ("orders", "Fecha límite")]:
        if column in bundle[name]:
            bundle[name][column] = pd.to_datetime(bundle[name][column], errors="coerce")
    bundle["cutoff"] = pd.to_datetime(data["cutoff"]) if data.get("cutoff") else pd.NaT
    if bundle["forecast"].empty or bundle["invoices"].empty:
        raise ValueError("La copia no contiene forecast y facturas")
    return bundle


def build_analysis(forecast, stock, invoices, cutoff, forecast_period=None):
    # Las exportaciones 001-901 se informan por separado, pero pertenecen a
    # otro plan comercial y no consumen el forecast nacional del mes.
    forecast_invoices = invoices[
        ~invoices["invoice"].astype(str).str.startswith("001-901-")
    ].copy()
    sold = forecast_invoices.groupby("code", as_index=False).agg(
        sold=("quantity", "sum"), net_sales=("net_sales", "sum")
    )
    master = forecast.merge(stock[["code", "available", "quantity", "expiry"]], on="code", how="outer")
    master = master.merge(sold, on="code", how="outer")
    names = pd.concat([
        forecast[["code", "product"]],
        stock[["code", "product"]]
    ]).dropna().drop_duplicates("code")
    master = master.drop(columns=["product"], errors="ignore").merge(names, on="code", how="left")
    for col in ["available", "quantity", "sold", "net_sales"]:
        master[col] = pd.to_numeric(master[col], errors="coerce").fillna(0)
    month_days = cutoff.days_in_month
    elapsed = cutoff.day / month_days
    days_remaining = month_days - cutoff.day
    days_observed = cutoff.day
    if forecast_period:
        start, end = forecast_period
        month_days = (end - start).days + 1
        days_observed = max(0, min(month_days, (cutoff.normalize() - start).days + 1))
        elapsed = days_observed / month_days
        days_remaining = month_days - days_observed
    master["advance"] = master["sold"] / master["forecast"].replace(0, pd.NA)
    master["remaining"] = (master["forecast"].fillna(0) - master["sold"]).clip(lower=0)
    master["missing_stock"] = (master["remaining"] - master["available"]).clip(lower=0)
    master["needed_per_day"] = master["remaining"] / max(days_remaining, 1)
    master["projection"] = master["sold"] / max(days_observed, 1) * month_days

    def status(row):
        if pd.isna(row["forecast"]):
            return "Hay que venderlo" if row["available"] > 0 else "Revisar dato"
        if row["forecast"] == 0:
            return "Hay que venderlo" if row["available"] > 0 else "Sin movimiento"
        if row["available"] == 0 and row["remaining"] > 0:
            return "No hay stock"
        if row["missing_stock"] > 0:
            return "Falta stock"
        if row["sold"] >= row["forecast"]:
            return "Meta cumplida"
        if row["advance"] > elapsed + .10:
            return "Más rápido"
        if row["advance"] < elapsed - .10:
            return "Va lento"
        return "Va bien"

    def action(row):
        if row["status"] == "No hay stock":
            return f"Reponer {row['remaining']:,.0f} unidades."
        if row["status"] == "Falta stock":
            return f"Reponer {row['missing_stock']:,.0f} unidades para cumplir."
        if row["status"] == "Hay que venderlo":
            return f"Vender el saldo: {row['available']:,.0f} unidades."
        if row["status"] == "Va lento":
            return f"Impulsar ventas: faltan {row['remaining']:,.0f} unidades."
        if row["status"] == "Más rápido":
            return "No promocionar. Revisar si el stock alcanzará."
        if row["status"] == "Va bien":
            return f"Mantener un ritmo de {row['needed_per_day']:,.0f} unidades por día."
        if row["status"] == "Meta cumplida":
            return "Meta cumplida. No promocionar."
        return "Revisar código o dato."

    master["status"] = master.apply(status, axis=1)
    master["action"] = master.apply(action, axis=1)
    order = {name: idx for idx, name in enumerate(["No hay stock", "Falta stock", "Va lento", "Hay que venderlo", "Más rápido", "Va bien", "Meta cumplida", "Revisar dato", "Sin movimiento"])}
    master["priority"] = master["status"].map(order).fillna(99)
    return master.sort_values(["priority", "missing_stock"], ascending=[True, False]).reset_index(drop=True), elapsed


def file_signature(file):
    if file is None:
        return None
    content = file.getvalue()
    return (file.name, len(content), zlib.crc32(content))


def prepare_weekly_order(raw, code_column, quantity_column):
    order = raw[[code_column, quantity_column]].copy()
    order.columns = ["code", "ordered"]
    order["code"] = order["code"].map(norm_code)
    order["ordered"] = pd.to_numeric(order["ordered"], errors="coerce")
    order = order.dropna(subset=["code", "ordered"])
    order = order[order["ordered"] > 0]
    return order.groupby("code", as_index=False)["ordered"].sum()


def order_number(value):
    return float(str(value).strip().replace(".", "").replace(",", ".")) if "," in str(value) else float(str(value).strip())


def tia_mappings(pdf):
    client_to_sku, barcode_to_sku = {}, {}
    for page in pdf.pages:
        # Los PDF nuevos de TIA imprimen la homologación como texto corrido:
        # código TIA (9) + descripción + código de barras (13) + SKU (8).
        # Leer este bloque por patrón evita depender de posiciones de columnas.
        text = page.extract_text() or ""
        for match in re.finditer(r"(?m)^(\d{9})\s+.*?\s+(\d{13})\s+(\d{8})\b", text):
            client, barcode, sku = match.groups()
            if sku != client:
                client_to_sku[client] = sku
                barcode_to_sku[barcode] = sku
        for table in page.extract_tables():
            for row in table:
                numbers = [re.sub(r"\D", "", str(cell or "")) for cell in row]
                client = next((value for value in numbers if len(value) == 9), "")
                barcode = next((value for value in numbers if len(value) == 13), "")
                sku = next((value for value in numbers if len(value) == 8), "")
                if client and barcode and sku and sku != client:
                    client_to_sku[client] = sku
                    if barcode:
                        barcode_to_sku[barcode] = sku
    return client_to_sku, barcode_to_sku


def parse_order_pdfs(files, forecast, stock):
    documents = []
    known_skus = set(forecast["code"].dropna().astype(str)) | set(stock["code"].dropna().astype(str))
    client_to_sku, barcode_to_sku = {}, {
        "7862123515891": "01020019", "7862123513842": "03020007",
        "7862123515495": "01020014", "7862123510391": "01020002",
        "7862123516430": "13020001", "7862123516447": "13020002",
        "7862123514139": "01020020",
    }
    barcode_candidates = {}
    for catalog in [forecast, stock]:
        for _, item in catalog.iterrows():
            match = re.search(r"\b\d{13}\b", str(item["product"]))
            if match and pd.notna(item["code"]):
                code = str(item["code"])
                candidate = barcode_candidates.setdefault(match.group(), {}).setdefault(code, set())
                if "handling_unit" in catalog.columns and pd.notna(item.get("handling_unit")):
                    candidate.add(float(item["handling_unit"]))
    barcode_to_sku.update({barcode: next(iter(codes)) for barcode, codes in barcode_candidates.items() if len(codes) == 1})
    ambiguous_barcodes = {barcode for barcode, codes in barcode_candidates.items() if len(codes) > 1}

    def resolve_barcode(barcode, units_per_case):
        candidates = barcode_candidates.get(barcode, {})
        if len(candidates) == 1:
            return next(iter(candidates))
        if len(candidates) > 1 and units_per_case is not None:
            matches = [code for code, handling_units in candidates.items() if float(units_per_case) in handling_units]
            if len(matches) == 1:
                return matches[0]
            return ""
        return barcode_to_sku.get(barcode, "")
    for file in files:
        pdf = pdfplumber.open(io.BytesIO(file.getvalue()))
        documents.append((file.name, pdf))
        tia, barcodes = tia_mappings(pdf)
        client_to_sku.update(tia)
        barcode_to_sku.update(barcodes)
        for page in pdf.pages:
            mapping_text = page.extract_text() or ""
            for match in re.finditer(r"(?m)^(\d{9})\s+.*?\s+(\d{13})\s+(\d{8,9})\b", mapping_text):
                client, barcode, provider_code = match.groups()
                sku = provider_code if len(provider_code) == 8 else barcode_to_sku.get(barcode, "")
                if sku:
                    client_to_sku[client] = sku
            for table in page.extract_tables():
                for line in table:
                    if len(line) < 8:
                        continue
                    client = re.sub(r"\D", "", str(line[0] or ""))
                    barcode = re.sub(r"\D", "", str(line[5] or ""))
                    if len(client) == 9 and barcode in barcode_to_sku:
                        client_to_sku[client] = barcode_to_sku[barcode]

    rows, errors = [], []
    try:
        for filename, pdf in documents:
            found = 0
            for page_no, page in enumerate(pdf.pages, 1):
                text = page.extract_text() or ""
                if "TIENDAS INDUSTRIALES ASOCIADAS" in text:
                    order_match = re.search(r"N[º°]\s*(\d{8,})", text)
                    order_id = order_match.group(1) if order_match else f"página {page_no}"
                    window = (
                        re.search(r"Desde El:\s*Hasta El:\s*(\d{4}-\d{2}-\d{2})\s+(\d{4}-\d{2}-\d{2})", text)
                        or re.search(r"Desde El:\s*(\d{4}-\d{2}-\d{2})\s*Hasta El:\s*(\d{4}-\d{2}-\d{2})", text)
                    )
                    loaded = re.search(r"Fecha Carga:(\d{4}-\d{2}-\d{2})", text)
                    order_date = pd.to_datetime(loaded.group(1)) if loaded else pd.NaT
                    start_date = pd.to_datetime(window.group(1)) if window else pd.NaT
                    end_date = pd.to_datetime(window.group(2)) if window else pd.NaT
                    for table in page.extract_tables():
                        for line in table:
                            cells = [str(cell or "").strip() for cell in line]
                            client_positions = [
                                position for position, cell in enumerate(cells)
                                if len(re.sub(r"\D", "", cell)) == 9
                                and re.fullmatch(r"\s*\d{9}\s*", cell)
                            ]
                            if not client_positions:
                                continue
                            client_position = client_positions[0]
                            client_code = re.sub(r"\D", "", cells[client_position])
                            numeric_before = []
                            for position, cell in enumerate(cells[:client_position]):
                                try:
                                    numeric_before.append((position, order_number(cell)))
                                except (ValueError, TypeError):
                                    pass
                            if not numeric_before:
                                continue
                            try:
                                units = numeric_before[0][1]
                            except (ValueError, TypeError):
                                continue
                            if len(client_code) != 9 or units <= 0:
                                continue
                            descriptions = [
                                cell.replace("\n", " ") for cell in cells[:client_position]
                                if cell and re.search(r"[A-Za-zÁÉÍÓÚÑáéíóúñ]", cell)
                            ]
                            description = max(descriptions, key=len) if descriptions else ""
                            boxes = numeric_before[1][1] if len(numeric_before) > 1 else None
                            units_per_case = units / boxes if boxes else None
                            rows.append({"Cliente": "TIA", "Orden": canonical_order(order_id), "Fecha pedido": order_date, "Fecha inicio": start_date, "Fecha límite": end_date, "Producto en pedido": description, "Referencia cliente": client_code, "Cajas": boxes, "Unidades por caja": units_per_case, "Unidades pedidas": units, "Código SKU": client_to_sku.get(client_code, ""), "Archivo": filename})
                            found += 1
                elif "CORPORACION EL ROSADO" in text:
                    for table in page.extract_tables():
                        if len(table) < 6 or not any("NUMERO DE ORDEN" in str(cell) for line in table[:5] for cell in line):
                            continue
                        order_id = next((str(line[2]) for line in table if str(line[0]).startswith("NUMERO DE ORDEN")), f"página {page_no}")
                        dates = re.search(r"FECHA DEL\s*(\d{4}\.\d{2}\.\d{2})\s+FECHA DE\s*(\d{4}\.\d{2}\.\d{2})", text)
                        order_date = pd.to_datetime(dates.group(1).replace(".", "-")) if dates else pd.NaT
                        end_date = pd.to_datetime(dates.group(2).replace(".", "-")) if dates else pd.NaT
                        for line in table:
                            if len(line) < 9 or not str(line[0] or "").isdigit() or not str(line[1] or "").isdigit():
                                continue
                            reference = re.sub(r"\D", "", str(line[5] or ""))
                            try:
                                packs, uxc = order_number(line[8]), order_number(line[7])
                            except (ValueError, TypeError):
                                continue
                            if packs <= 0 or uxc <= 0:
                                continue
                            if len(reference) == 8:
                                sku = reference
                            elif len(reference) == 7 and reference.zfill(8) in known_skus:
                                sku = reference.zfill(8)
                            else:
                                sku = resolve_barcode(reference, uxc)
                            rows.append({"Cliente": "El Rosado", "Orden": canonical_order(order_id), "Fecha pedido": order_date, "Fecha inicio": order_date, "Fecha límite": end_date, "Producto en pedido": str(line[2] or "").replace("\n", " "), "Referencia cliente": reference, "Cajas": packs, "Unidades por caja": uxc, "Unidades pedidas": packs * uxc, "Código SKU": sku, "Archivo": filename})
                            found += 1
                elif "CORPORACION FAVORITA" in text and "Pedida" in text:
                    blocks = re.split(r"(?=Tda/Alm/CDI:)", text)
                    for block_no, block in enumerate(blocks, 1):
                        if "IT D e s c r i p c i o n" not in block:
                            continue
                        order_match = re.search(r"ORDEN COMPRA[^\n]*?50\s*:\s*(\d+)\s+(\d+)\s+(\d+)", block)
                        order_id = "".join(order_match.groups()) if order_match else f"página {page_no}, bloque {block_no}"
                        elaborated = re.search(r"Fecha Elabora:\s*(\d{2}/[A-Z]{3}/\d{4})", block)
                        valid = re.search(r"Fecha Vigencia:\s*(\d{2}/[A-Z]{3}/\d{4})", block)
                        cancelled = re.search(r"Fecha Cancela:\s*(\d{2}/[A-Z]{3}/\d{4})", block)
                        month_map = {"ENE":"JAN", "ABR":"APR", "AGO":"AUG", "DIC":"DEC"}
                        def super_date(match):
                            if not match:
                                return pd.NaT
                            value = match.group(1)
                            for es, en in month_map.items():
                                value = value.replace(es, en)
                            return pd.to_datetime(value, format="%d/%b/%Y", errors="coerce")
                        for line in block.splitlines():
                            if not re.match(r"^\d{2}[A-Z]", line):
                                continue
                            match = re.search(r"\*?\s*(\d{13})\s+(\d+)\s+\d+\.\d+.*?\s+(\d+(?:\.\d+)?)$", line)
                            if not match:
                                errors.append(f"{filename}: no pude leer una línea de Supermaxi: {line[:85]}")
                                continue
                            barcode, uxc, packs = match.groups()
                            packs, uxc = float(packs), float(uxc)
                            description = line[2:match.start()].strip()
                            rows.append({"Cliente": "Supermaxi", "Orden": canonical_order(order_id), "Fecha pedido": super_date(elaborated), "Fecha inicio": super_date(valid), "Fecha límite": super_date(cancelled), "Producto en pedido": description, "Referencia cliente": barcode, "Cajas": packs, "Unidades por caja": uxc, "Unidades pedidas": packs * uxc, "Código SKU": resolve_barcode(barcode, uxc), "Archivo": filename})
                            found += 1
            if not found:
                errors.append(f"{filename}: no reconocí líneas de pedido. Revise el formato del PDF.")
    finally:
        for _, pdf in documents:
            pdf.close()
    result = pd.DataFrame(rows)
    if not result.empty:
        # Un mismo pedido suele descargarse varias veces con nombres distintos.
        # Evitamos sumar dos veces exactamente la misma línea de la misma orden.
        identity_columns = [
            "Cliente", "Orden", "Producto en pedido", "Referencia cliente",
            "Cajas", "Unidades por caja", "Unidades pedidas",
        ]
        repeated = result.duplicated(subset=identity_columns, keep="first")
        if repeated.any():
            repeated_files = sorted(result.loc[repeated, "Archivo"].dropna().astype(str).unique())
            repeated_orders = sorted(result.loc[repeated, "Orden"].dropna().astype(str).unique())
            errors.append(
                "AVISO_DUPLICADO: Se encontraron "
                f"{int(repeated.sum())} líneas repetidas en {', '.join(repeated_files)}. "
                f"Corresponden a la(s) misma(s) orden(es) {', '.join(repeated_orders)}; "
                "se conservaron una sola vez para no duplicar cantidades."
            )
            result = result.loc[~repeated].reset_index(drop=True)
        result["Revisión"] = result.apply(
            lambda line: "Código de barras ambiguo: revise SKU" if not line["Código SKU"] and line["Referencia cliente"] in ambiguous_barcodes
            else "SKU no identificado: complete código" if not line["Código SKU"]
            else "Código completado con cero inicial: confirme producto" if len(line["Referencia cliente"]) == 7 and line["Código SKU"] == line["Referencia cliente"].zfill(8)
            else "Empatado por unidades por caja: confirme SKU" if line["Referencia cliente"] in ambiguous_barcodes
            else "Confirme código y unidades", axis=1,
        )
    return result, errors


def analyze_weekly_order(order, forecast, stock, invoices):
    billed = invoices[["code", "invoice", "quantity"]].copy()
    billed["type"] = billed["invoice"].astype(str).map(
        lambda number: "export" if number.startswith("001-901-") else "normal" if number.startswith("001-100-") else "other"
    )
    sold = billed.pivot_table(index="code", columns="type", values="quantity", aggfunc="sum", fill_value=0).reset_index()
    for invoice_type in ["normal", "export", "other"]:
        if invoice_type not in sold:
            sold[invoice_type] = 0
    # La exportación sigue visible en el detalle, pero no reduce el forecast.
    sold["sold"] = sold[["normal", "other"]].sum(axis=1)
    names = pd.concat([forecast[["code", "product"]], stock[["code", "product"]]]).drop_duplicates("code")
    result = order.merge(forecast[["code", "forecast"]], on="code", how="left")
    result = result.merge(stock[["code", "available"]], on="code", how="left")
    result = result.merge(sold, on="code", how="left")
    result = result.merge(names, on="code", how="left")
    result["available"] = pd.to_numeric(result["available"], errors="coerce").fillna(0).clip(lower=0)
    for column in ["normal", "export", "other", "sold"]:
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0)
    result["forecast_remaining"] = (result["forecast"] - result["sold"]).clip(lower=0)
    result["fits_forecast"] = result[["ordered", "forecast_remaining"]].fillna(0).min(axis=1)
    result["outside_forecast"] = result["ordered"] - result["fits_forecast"]
    result["forecast_after_order"] = (result["forecast_remaining"] - result["ordered"]).clip(lower=0)
    result["status"] = result.apply(
        lambda row: "Sin forecast" if pd.isna(row["forecast"])
        else "Supera el forecast" if row["outside_forecast"] > 0
        else "Cabe en el forecast", axis=1,
    )
    result["product"] = result["product"].fillna("Producto no identificado")
    return result.sort_values(["outside_forecast", "ordered"], ascending=False).reset_index(drop=True)


def reconcile_fill_rate(orders, invoices, as_of):
    if orders.empty:
        return pd.DataFrame(), pd.DataFrame()
    order_lines = orders.copy()
    order_lines["Orden"] = order_lines["Orden"].map(canonical_order)
    order_lines["Código SKU"] = order_lines["Código SKU"].map(norm_code)
    order_lines["Unidades pedidas"] = pd.to_numeric(order_lines["Unidades pedidas"], errors="coerce").fillna(0)
    order_lines = order_lines[order_lines["Código SKU"].notna() & (order_lines["Unidades pedidas"] > 0)]
    keys = ["Cliente", "Orden", "Código SKU"]
    line_summary = order_lines.groupby(keys, as_index=False).agg(
        Fecha_pedido=("Fecha pedido", "min"), Fecha_inicio=("Fecha inicio", "min"), Fecha_limite=("Fecha límite", "max"),
        Producto=("Producto en pedido", "first"), Unidades_pedidas=("Unidades pedidas", "sum"),
    )
    billed = invoices.copy()
    if "purchase_order" not in billed:
        billed["purchase_order"] = ""
    billed["Orden"] = billed["purchase_order"].map(canonical_order)
    billed["Código SKU"] = billed["code"].map(norm_code)
    billed = billed[billed["Orden"].ne("")]
    billed_summary = billed.groupby(["Orden", "Código SKU"], as_index=False).agg(
        Unidades_facturadas=("quantity", "sum"), Facturas=("invoice", "nunique"), Ultima_factura=("date", "max")
    )
    detail = line_summary.merge(billed_summary, on=["Orden", "Código SKU"], how="left")
    detail["Unidades_facturadas"] = pd.to_numeric(detail["Unidades_facturadas"], errors="coerce").fillna(0)
    detail["Facturas"] = pd.to_numeric(detail["Facturas"], errors="coerce").fillna(0)
    detail["Unidades_cumplidas"] = detail[["Unidades_pedidas", "Unidades_facturadas"]].min(axis=1)
    detail["Pendiente"] = (detail["Unidades_pedidas"] - detail["Unidades_cumplidas"]).clip(lower=0)
    detail["Fill_rate"] = detail["Unidades_cumplidas"] / detail["Unidades_pedidas"].replace(0, pd.NA)
    today = pd.Timestamp(as_of).normalize()
    detail["Estado_plazo"] = detail["Fecha_limite"].map(
        lambda date: "Fecha sin identificar" if pd.isna(date) else "En plazo" if pd.Timestamp(date).normalize() >= today else "Vencida"
    )
    detail["Resultado"] = detail.apply(
        lambda row: "Completa" if row["Pendiente"] <= 0 else "En plazo" if row["Estado_plazo"] == "En plazo" else "Incumplida" if row["Estado_plazo"] == "Vencida" else "Revisar", axis=1
    )
    summary = detail.groupby(["Cliente", "Orden"], as_index=False).agg(
        Fecha_pedido=("Fecha_pedido", "min"), Fecha_inicio=("Fecha_inicio", "min"), Fecha_limite=("Fecha_limite", "max"),
        Pedidas=("Unidades_pedidas", "sum"), Facturadas=("Unidades_cumplidas", "sum"), Pendientes=("Pendiente", "sum"),
        Productos=("Código SKU", "nunique"), Productos_completos=("Pendiente", lambda values: int((values <= 0).sum())),
        Facturas=("Facturas", "sum"), Estado_plazo=("Estado_plazo", "first"),
    )
    summary["Fill_rate"] = summary["Facturadas"] / summary["Pedidas"].replace(0, pd.NA)
    summary["Resultado"] = summary.apply(
        lambda row: "Completa" if row["Pendientes"] <= 0 else "En plazo" if row["Estado_plazo"] == "En plazo" else "Incumplida" if row["Estado_plazo"] == "Vencida" else "Revisar", axis=1
    )
    return summary.sort_values(["Fecha_limite", "Cliente"], ascending=[False, True]), detail


def forecast_signal(row):
    if pd.isna(row["forecast"]) or row["outside_forecast"] > 0 or row["forecast_after_order"] <= 0:
        return "🔴 Sin forecast"
    if row["forecast_after_order"] <= row["forecast"] * 0.20:
        return "🟡 Queda poco"
    return "🟢 Hay margen"


def validate_bundle(forecast_data, stock_data, invoice_data, new_invoice_data=None):
    errors, warnings = [], []
    if forecast_data.empty:
        errors.append("El forecast no contiene productos.")
    if forecast_data["code"].isna().any() or forecast_data["code"].duplicated().any():
        errors.append("El forecast tiene códigos vacíos o duplicados.")
    if stock_data.empty:
        errors.append("El stock no contiene productos.")
    if stock_data["code"].isna().any() or stock_data["code"].duplicated().any():
        errors.append("El stock tiene códigos vacíos o duplicados.")
    if invoice_data.empty:
        errors.append("No se pudieron leer líneas de producto en las facturas.")
    required_invoice = {"invoice", "date", "code", "quantity", "net_sales"}
    if not required_invoice.issubset(invoice_data.columns):
        errors.append("Las facturas no contienen todos los campos necesarios.")
    elif invoice_data[list(required_invoice)].isna().any().any():
        errors.append("Existen líneas de factura incompletas.")
    if new_invoice_data is not None and not new_invoice_data.empty:
        master_codes = set(forecast_data["code"]) | set(stock_data["code"])
        outside = sorted(set(new_invoice_data["code"]) - master_codes)
        if outside:
            warnings.append(f"{len(outside)} códigos facturados no están en forecast ni stock: {', '.join(outside[:8])}")
    return errors, warnings


# Dos controles comerciales dentro de la misma aplicación. Cada empresa usa
# claves de navegador distintas para evitar que forecast, stock, facturas,
# pedidos, rentabilidad o cierres se mezclen entre sí.
ROSADO_TARGETS = {"2027-01": 40000, "2027-02": 42000, "2027-03": 43000}
ROSADO_FORECAST = [
    ("01020019", "7862123515891", "Coco ZICO 190 ml", "Unidad", 1.9692, False, 5050, 5150, 5100),
    ("01020002", "7862123510391", "Coco ZICO 450 ml", "Unidad", 5.32, False, 1600, 1700, 1750),
    ("01020018", "7862123515815", "Coco ZICO 900 ml x2", "Pack", 9.0483, False, 750, 800, 825),
    ("13020001", "7862123516430", "Chía ZICO 80 g", "Unidad", .70, False, 9500, 10000, 10200),
    ("13020002", "7862123516447", "Linaza ZICO 100 g", "Unidad", .40, True, 5500, 5750, 6000),
    ("02020002", "7862123516478", "Almidón de yuca ZICO 320 g", "Unidad", .70, True, 1600, 1700, 1800),
    ("01010016", "7862123511916", "Coco MCT Karay 250 ml", "Unidad", 4.3833, False, 475, 500, 525),
    ("01020013", "7862123515570", "Coco ZICO para fritura 220 ml", "Unidad", 2.9192, False, 650, 700, 725),
    ("01020017", "7862123515846", "Coco MCT spray Karay 250 ml", "Unidad", 4.80, True, 140, 150, 160),
    ("03120001", "7862123513712", "Crema de pistacho Karay 190 g", "Unidad", 7.00, True, 20, 25, 30),
    ("01140001", "7861003037553", "Sunshine", "Unidad", 0., False, 0, 0, 0),
]
ROSADO_FIELDS = {
    "fecha": ("fecha", "fecha de factura", "fecha de emision", "invoice date"),
    "tipo": ("tipo", "tipo de documento", "move type"),
    "documento": ("documento", "numero", "numero de documento", "numero de factura", "factura"),
    "estado": ("estado", "state"),
    "cliente": ("cliente", "partner", "contacto"),
    "empresa": ("empresa", "compania", "empresa emisora", "company"),
    "sku": ("sku", "ean", "codigo", "referencia interna", "codigo de barras", "codigo interno"),
    "cantidad": ("cantidad", "quantity"),
    "subtotal": ("subtotal", "subtotal sin iva", "importe sin impuestos", "subtotal sin impuestos"),
    "id_linea": ("id linea", "id de linea", "identificador de linea", "id externo de linea"),
}


def rosado_label(value):
    normalized = unicodedata.normalize("NFKD", str(value).casefold())
    return re.sub(r"[^a-z0-9]+", " ", "".join(c for c in normalized if not unicodedata.combining(c))).strip()


def rosado_id(value):
    value = str(value).strip()
    sku = re.search(r"\[(\d+)\]", value)
    if sku:
        value = sku.group(1)
    if value.isdecimal() and len(value) == 7:
        value = value.zfill(8)
    return value


def rosado_amount(value):
    value = str(value).strip().replace("$", "").replace(" ", "")
    if "," in value:
        value = value.replace(".", "").replace(",", ".") if value.rfind(",") > value.rfind(".") else value.replace(",", "")
    return float(value)


def kam_document_number(value):
    text = str(value).strip()
    match = re.search(r"\b\d{3}-\d{3}-\d{9}\b", text)
    return match.group() if match else text


def rosado_invoice_preview(raw, mapping, saved, account="El Rosado"):
    seen_ids = {row["id_linea"]: row for row in saved if row["id_linea"]}
    pdf_documents = {(row["tipo"], kam_document_number(row["documento"])) for row in saved if str(row["id_linea"]).startswith("pdf:")}
    seen_signatures = {tuple(row[field] for field in ROSADO_FIELDS if field != "id_linea") for row in saved}
    preview = []
    for index, source in enumerate(raw.to_dict("records"), 2):
        row = {field: str(source.get(column, "")).strip() for field, column in mapping.items()}
        row.setdefault("id_linea", "")
        status, reason = "Válida", ""
        customer = rosado_label(row["cliente"])
        company = rosado_label(row["empresa"])
        kind = rosado_label(row["tipo"])
        customers = {
            "El Rosado": {"corporacion el rosado", "corporacion el rosado sa", "corporacion el rosado s a", "0990004196001"},
            "Favorita": {"corporacion favorita", "corporacion favorita ca", "corporacion favorita c a"},
            "TÍA": {"tia", "tiendas industriales asociadas tia sa", "tiendas industriales asociadas tia s a",
                    "tiendas industrial asociadas tia s a", "tiendas industriales asociadas sa", "0990017514001"},
            "Santa María": {"mega santamaria s a", "mega santamaria sa", "mega santa maria s a", "mega santa maria sa"},
        }
        if customer not in customers[account] or company not in {"zico", "sociedad civil y comercial zico", "1792651948001"}:
            status, reason = "Excluida", "Cliente o emisor fuera del alcance"
        elif rosado_label(row["estado"]) not in {"publicado", "publicada", "posted"}:
            status, reason = "Excluida", "Documento sin estado publicado"
        else:
            try:
                if kind not in {"factura", "factura de cliente", "out invoice", "customer invoice", "nota de credito", "nota de credito de cliente", "out refund", "credit note", "customer credit note"}:
                    raise ValueError("Tipo de documento no reconocido")
                if not row["documento"] or not row["sku"]:
                    raise ValueError("Falta documento o SKU/EAN")
                row["tipo"] = "Nota de crédito" if kind in {"nota de credito", "nota de credito de cliente", "out refund", "credit note", "customer credit note"} else "Factura"
                row["fecha"] = pd.Timestamp(pd.to_datetime(row["fecha"], dayfirst=not bool(re.match(r"^\d{4}-", row["fecha"])))).date().isoformat()
                row["sku"] = rosado_id(row["sku"])
                row["empresa"], row["cliente"], row["estado"] = "ZICO", {"El Rosado": "Corporación El Rosado", "Favorita": "Corporación Favorita", "TÍA": "TÍA", "Santa María": "MEGA SANTAMARIA S A"}[account], "Publicado"
                for field in ("cantidad", "subtotal"):
                    amount = rosado_amount(row[field])
                    if not float("-inf") < amount < float("inf"):
                        raise ValueError("Cantidad o subtotal inválido")
                    row[field] = -abs(amount) if row["tipo"] == "Nota de crédito" else amount
                signature = tuple(row[field] for field in ROSADO_FIELDS if field != "id_linea")
                line_id = row["id_linea"]
                if (row["tipo"], kam_document_number(row["documento"])) in pdf_documents:
                    status, reason = "Duplicada", "Documento guardado en la carga general de PDF"
                elif line_id and line_id in seen_ids:
                    previous = seen_ids[line_id]
                    same = all(previous[field] == row[field] for field in ROSADO_FIELDS)
                    status, reason = ("Duplicada", "ID de línea ya registrado") if same else ("Revisar", "ID de línea con valores distintos")
                elif not line_id and signature in seen_signatures:
                    status, reason = "Revisar", "Coincidencia sin ID de línea"
                if status == "Válida" and line_id:
                    seen_ids[line_id] = row
                seen_signatures.add(signature)
            except (ValueError, TypeError) as exc:
                status, reason = "Revisar", str(exc)
        preview.append({"fila": index, "resultado": status, "motivo": reason, **row})
    return pd.DataFrame(preview)


def rosado_view():
    st.title("ZICO · Corporación El Rosado")
    with st.expander("Resumen mensual del cliente"):
        client_monthly_summary("El Rosado")
    st.caption("Control comercial T1 2027 · USD sin IVA · Ecuador continental")
    data = st.session_state.setdefault("rosado_data", {})
    command = st.session_state.get("rosado_command", {"action": "load", "revision": "initial", "payload": ""})
    result = browser_store(**command, storage_key="control-comercial-el-rosado-v1", key="rosado_browser_store")
    if isinstance(result, dict) and result.get("action") == "loaded" and not st.session_state.get("rosado_loaded"):
        st.session_state.rosado_loaded = True
        if result.get("payload"):
            try:
                st.session_state.rosado_data = json.loads(zlib.decompress(base64.b64decode(result["payload"])))
            except (ValueError, zlib.error):
                st.warning("No se pudo recuperar el corte guardado.")
        st.rerun()
    if isinstance(result, dict) and result.get("action") == "error":
        st.error("El navegador no pudo guardar los datos. Conserva los archivos originales.")

    def save():
        payload = base64.b64encode(zlib.compress(json.dumps(data, ensure_ascii=False).encode())).decode()
        st.session_state.rosado_command = {"action": "save", "revision": uuid.uuid4().hex, "payload": payload}
        st.rerun()

    local_saved = data.get("invoices", [])
    saved = central_kam_invoices("El Rosado", local_saved)
    st.subheader("1. Cargar facturación de Odoo")
    upload = st.file_uploader("Líneas de factura (.xlsx o .csv)", type=["xlsx", "csv"], key="rosado_invoice_upload")
    if upload:
        try:
            source = io.BytesIO(upload.getvalue())
            raw = pd.read_csv(source, sep=None, engine="python", dtype=str, keep_default_na=False) if upload.name.lower().endswith(".csv") else pd.read_excel(source, dtype=str, keep_default_na=False)
            columns = list(raw)
            mapping = {}
            with st.expander("Correspondencia de columnas", expanded=True):
                fields = st.columns(3)
                for position, (field, aliases) in enumerate(ROSADO_FIELDS.items()):
                    options = [""] + columns
                    guess = next((column for column in columns if rosado_label(column) in aliases), "")
                    mapping[field] = fields[position % 3].selectbox(field.replace("_", " ").capitalize(), options, index=options.index(guess), key=f"rosado_column_{field}")
            required = [field for field in ROSADO_FIELDS if field != "id_linea"]
            if any(not mapping[field] for field in required):
                st.info("Selecciona las columnas obligatorias. El ID de línea es opcional.")
            elif not raw.empty:
                preview = rosado_invoice_preview(raw, mapping, saved)
                counts = preview.resultado.value_counts()
                st.caption(" · ".join(f"{label}: {counts.get(label, 0)}" for label in ["Válida", "Duplicada", "Excluida", "Revisar"]))
                st.dataframe(preview, hide_index=True)
                dubious = preview.loc[preview.motivo.eq("Coincidencia sin ID de línea"), "fila"].tolist()
                approved = st.multiselect("Coincidencias verificadas como líneas distintas", dubious)
                accepted = preview.loc[preview.resultado.eq("Válida") | preview.fila.isin(approved), list(ROSADO_FIELDS)]
                batch_id = file_signature(upload)[1:]
                batches = data.setdefault("loads", [])
                repeated_batch = any(entry.get("archivo_id") == list(batch_id) for entry in batches)
                if repeated_batch:
                    st.caption("Este archivo ya se procesó. Las filas dudosas quedan visibles para revisar.")
                if st.button("Confirmar carga válida", type="primary", disabled=accepted.empty or repeated_batch):
                    data["invoices"] = local_saved + accepted.to_dict("records")
                    batches.append({"archivo": upload.name, "archivo_id": list(batch_id), "cargado en Ecuador": pd.Timestamp.now(tz="America/Guayaquil").strftime("%d/%m/%Y %H:%M"), "corte": max(row["fecha"] for row in data["invoices"]), **{key: int(value) for key, value in counts.items()}, "aceptadas": len(accepted)})
                    save()
        except (ValueError, OSError, UnicodeError) as exc:
            st.error(f"No se pudo leer el archivo: {exc}")

    catalog_columns = ["SKU", "EAN", "Producto", "Unidad comercial", "Precio neto", "Provisional", *ROSADO_TARGETS]
    catalog = pd.DataFrame(data.get("catalog", [dict(zip(catalog_columns, row)) for row in ROSADO_FORECAST]))
    if "Estado" not in catalog:
        catalog["Estado"] = ["Pendiente de habilitación y pedido" if sku == "01140001" else "Activo" for sku in catalog.SKU]
    ids = {rosado_id(value): row.SKU for row in catalog.itertuples() for value in (row.SKU, row.EAN) if value}
    fact = pd.DataFrame(saved, columns=list(ROSADO_FIELDS))
    fact["sku"] = fact.sku.map(lambda value: ids.get(value, value))
    fact["fecha"] = pd.to_datetime(fact.fecha)
    cut = fact.fecha.max()
    now = pd.Timestamp.now(tz="America/Guayaquil").tz_localize(None).normalize()
    st.subheader("2. Ver la brecha")
    month = st.selectbox("Mes de control", list(ROSADO_TARGETS), format_func=lambda value: {"2027-01": "Enero 2027", "2027-02": "Febrero 2027", "2027-03": "Marzo 2027"}[value])
    start = pd.Timestamp(month + "-01")
    end = start + pd.offsets.MonthEnd()
    monthly = fact.loc[fact.fecha.between(start, end)]
    quarter = fact.loc[fact.fecha.between("2027-01-01", "2027-03-31")]
    month_cut = min(end, cut) if pd.notna(cut) else min(end, now)
    week_start = month_cut - pd.Timedelta(days=month_cut.dayofweek)
    weekly = fact.loc[fact.fecha.between(week_start, month_cut)]
    actual = float(monthly.subtotal.sum())
    target = ROSADO_TARGETS[month]
    gap = max(0., target - actual)
    remaining_days = max(0, (end - max(start - pd.Timedelta(days=1), month_cut)).days)
    pace = gap * 7 / remaining_days if remaining_days else None
    st.caption(f"Último corte disponible: {cut:%d/%m/%Y} · Semana del {week_start:%d/%m} al {month_cut:%d/%m}" if pd.notna(cut) else "Sin facturación cargada.")
    cards = st.columns(3)
    cards[0].metric("Facturación de la semana", f"${weekly.subtotal.sum():,.2f}" if pd.notna(cut) else "—")
    cards[1].metric("Facturación del mes", f"${actual:,.2f}", f"{actual / target:.1%} de la meta")
    cards[2].metric("Facturación T1", f"${quarter.subtotal.sum():,.2f}", f"{quarter.subtotal.sum() / 125000:.1%} de $125.000")
    cards = st.columns(3)
    cards[0].metric("Faltante del mes", f"${gap:,.2f}")
    cards[1].metric("Faltante del trimestre", f"${max(0, 125000 - quarter.subtotal.sum()):,.2f}")
    cards[2].metric("Ritmo requerido por semana", f"${pace:,.2f}" if pace is not None else "Mes cerrado")

    orders = pd.DataFrame(data.get("orders", []), columns=["OC", "SKU", "Fecha prevista", "Neto pendiente USD", "Confirmada"])
    due = pd.to_datetime(orders["Fecha prevista"], errors="coerce")
    coverage = float(pd.to_numeric(orders.loc[due.between(max(start, month_cut), end) & orders.Confirmada.eq(True), "Neto pendiente USD"], errors="coerce").sum())
    st.caption(f"Órdenes confirmadas facturables dentro del mes: ${coverage:,.2f}. Cubren ${min(gap, coverage):,.2f} de la brecha.")

    view = st.radio("Detalle por producto", ["Mes", "Semana", "Trimestre"], horizontal=True)
    detail_week = week_start
    if view == "Semana":
        first_monday = start - pd.Timedelta(days=start.dayofweek)
        weeks = list(pd.date_range(first_monday, end, freq="W-MON"))
        detail_week = st.selectbox(
            "Semana del detalle", weeks,
            index=weeks.index(week_start) if week_start in weeks else 0,
            format_func=lambda value: f"{max(start, value):%d/%m} al {min(end, value + pd.Timedelta(days=6)):%d/%m}",
        )
    chosen = monthly if view == "Mes" else monthly.loc[monthly.fecha.between(detail_week, detail_week + pd.Timedelta(days=6))] if view == "Semana" else quarter
    def product_table(lines, period):
        table = catalog.copy()
        totals = lines.groupby("sku")[["cantidad", "subtotal"]].sum()
        unknown = totals.index.difference(table.SKU)
        if len(unknown):
            table = pd.concat([table, pd.DataFrame({"SKU": unknown, "Producto": unknown, "Unidad comercial": "Sin clasificar", "Estado": "Revisar referencia"})], ignore_index=True)
        table["Unidades objetivo"] = table[list(ROSADO_TARGETS)].sum(axis=1) if period == "Trimestre" else table[month]
        if period == "Semana":
            overlap = max(0, (min(end, detail_week + pd.Timedelta(days=6)) - max(start, detail_week)).days + 1)
            table["Unidades objetivo"] *= overlap / end.day
        table["Unidades facturadas"] = table.SKU.map(totals.cantidad).fillna(0)
        table["Facturado USD"] = table.SKU.map(totals.subtotal).fillna(0)
        table["Objetivo USD"] = table["Unidades objetivo"] * table["Precio neto"]
        table["Brecha USD"] = table["Objetivo USD"] - table["Facturado USD"]
        table["Precio neto efectivo"] = table["Facturado USD"] / table["Unidades facturadas"].where(table["Unidades facturadas"].ne(0))
        return table.sort_values("Brecha USD", ascending=False)

    products = product_table(chosen, view)
    filters = st.columns(2)
    sku_filter = filters[0].multiselect("SKU", products.SKU.tolist())
    status_filter = filters[1].multiselect("Estado comercial", sorted(products.Estado.unique()))
    shown = products.loc[(products.SKU.isin(sku_filter) if sku_filter else True) & (products.Estado.isin(status_filter) if status_filter else True)] if sku_filter or status_filter else products
    shown = shown[["SKU", "Producto", "Unidad comercial", "Unidades objetivo", "Unidades facturadas", "Objetivo USD", "Facturado USD", "Brecha USD", "Precio neto efectivo", "Estado", "Provisional"]]
    st.dataframe(shown, hide_index=True, column_config={"Provisional": st.column_config.CheckboxColumn("Precio provisional")})

    st.subheader("3. Abrir las tres acciones de la semana")
    monthly_products = product_table(monthly, "Mes")
    priorities = monthly_products.loc[monthly_products["Brecha USD"].gt(0)].head(3)
    fallback = monthly_products.loc[~monthly_products.SKU.isin(priorities.SKU)]
    priorities = pd.concat([priorities, fallback]).head(3)
    actions = []
    due_date = now + pd.Timedelta(days=2)
    for priority, row in enumerate(priorities.to_dict("records"), 1):
        price_check = bool(row["Provisional"])
        actions.append({
            "Prioridad": priority, "Producto": row["Producto"],
            "Acción": "Validar precio neto y margen con Finanzas" if price_check else "Asegurar la siguiente OC y confirmar fecha de facturación",
            "Responsable": "Diego Vinueza", "Fecha": due_date.strftime("%d/%m/%Y"),
            "KPI": "Precio y margen validados" if price_check else "Unidades confirmadas y fecha de facturación",
            "Impacto neto": "Faltan costo y precio aprobado" if price_check else "Faltan unidades incrementales confirmadas y precio neto",
        })
    report = {
        "corte": cut.strftime("%d/%m/%Y") if pd.notna(cut) else "Sin corte",
        "mes": month, "facturacion_usd": actual, "avance": actual / target, "faltante_usd": gap,
        "ritmo_semanal": pace, "sku_brecha": priorities[["SKU", "Producto", "Brecha USD"]].fillna(0).to_dict("records"),
        "acciones": actions,
    }
    with st.expander("Reporte semanal KAM"):
        st.markdown(f"**Cómo vamos.** ${actual:,.2f} facturados en {month}, {actual / target:.1%} de la meta. Corte {report['corte']}.")
        st.markdown(f"**Qué nos falta.** ${gap:,.2f}. " + (f"Ritmo de ${pace:,.2f} por semana." if pace is not None else "Periodo cerrado."))
        st.dataframe(report["sku_brecha"], hide_index=True)
        st.markdown("**Qué hacemos ahora**")
        st.dataframe(actions, hide_index=True)
        if st.button("Guardar reporte semanal"):
            data.setdefault("reports", []).append(report)
            save()

    with st.expander("Editar forecast y referencias"):
        st.caption(f"Forecast inicial T1: ${sum(row[4] * sum(row[6:]) for row in ROSADO_FORECAST):,.2f}. Los precios provisionales requieren validación de Finanzas.")
        edited = st.data_editor(catalog, hide_index=True, num_rows="dynamic", column_config={"SKU": st.column_config.TextColumn(), "EAN": st.column_config.TextColumn(), "Provisional": st.column_config.CheckboxColumn("Precio provisional")})
        if st.button("Guardar forecast"):
            edited = edited.fillna({"EAN": "", "Estado": "Activo", "Provisional": False})
            edited["SKU"] = edited.SKU.fillna("").map(rosado_id)
            edited["EAN"] = edited.EAN.astype(str).str.strip()
            numeric = edited[["Precio neto", *ROSADO_TARGETS]].apply(pd.to_numeric, errors="coerce")
            if edited.SKU.eq("").any() or edited.SKU.duplicated().any() or edited.loc[edited.EAN.ne(""), "EAN"].duplicated().any() or numeric.isna().any().any() or numeric.lt(0).any().any() or len(edited) < 3:
                st.error("Completa SKU únicos, EAN sin repetir y metas y precios no negativos. Conserva al menos tres referencias.")
            else:
                edited[numeric.columns] = numeric
                data["catalog"] = edited.to_dict("records")
                save()
    with st.expander("Órdenes confirmadas pendientes"):
        st.caption("Registra el saldo neto por OC y SKU con la fecha prevista de facturación.")
        edited_orders = st.data_editor(orders, hide_index=True, num_rows="dynamic")
        if st.button("Guardar órdenes confirmadas"):
            data["orders"] = json.loads(edited_orders.to_json(orient="records", date_format="iso"))
            save()
    with st.expander("Promociones y seguimiento de Trade"):
        default_promos = [{"Desde": "2026-12-14", "Hasta": "2026-12-28", "SKU": sku, "Descuento %": 10., "Volumen objetivo": 0., "PVP acordado": 0., "Estado": "Enviada, pendiente de confirmación", "Trade": sku != "13020001"} for sku in ("01020002", "01020018", "13020001")]
        promos = pd.DataFrame(data.get("promos", default_promos))
        edit_promos = st.data_editor(promos, hide_index=True, num_rows="dynamic")
        if st.button("Guardar promociones"):
            data["promos"] = json.loads(edit_promos.to_json(orient="records", date_format="iso"))
            save()
        promo_results = []
        for promo in promos.to_dict("records"):
            since, until = pd.to_datetime([promo["Desde"], promo["Hasta"]], errors="coerce")
            eligible = fact.loc[fact.fecha.between(since, until) & fact.sku.eq(rosado_id(promo["SKU"]))]
            provisional_price = catalog.set_index("SKU")["Precio neto"].get(rosado_id(promo["SKU"]))
            confirmed = rosado_label(promo["Estado"]) in {"confirmada", "confirmado", "vigente", "finalizada"}
            funded = float(eligible.cantidad.sum()) * provisional_price * float(promo["Descuento %"] or 0) / 100 if confirmed and pd.notna(provisional_price) else None
            promo_results.append({**promo, "Unidades facturadas": eligible.cantidad.sum(), "Facturación neta USD": eligible.subtotal.sum(), "Aporte estimado USD": funded})
        if promo_results:
            st.dataframe(promo_results, hide_index=True)
            st.caption("Seguimiento Trade: " + ", ".join(promos.loc[promos.Trade.eq(True), "SKU"].astype(str)) + ". Responsable Trade para precio en caja, stock y exhibición.")
    with st.expander("Sell-out de El Rosado"):
        st.caption("Carga un archivo con columnas Fecha, SKU o EAN, y Unidades. Se usa para rotación.")
        retail = st.file_uploader("Ventas del portal (.xlsx o .csv)", type=["xlsx", "csv"], key="rosado_sellout")
        if retail:
            try:
                source = io.BytesIO(retail.getvalue())
                detail = pd.read_csv(source, sep=None, engine="python", dtype=str) if retail.name.lower().endswith(".csv") else pd.read_excel(source, dtype=str)
                detail.columns = [rosado_label(column) for column in detail.columns]
                detail = detail.rename(columns={"ean": "sku"})
                detail = detail[["fecha", "sku", "unidades"]].copy()
                detail["fecha"] = pd.to_datetime(detail.fecha, dayfirst=True).dt.strftime("%Y-%m-%d")
                detail["sku"] = detail.sku.map(rosado_id)
                detail["unidades"] = detail.unidades.map(rosado_amount)
                st.dataframe(detail, hide_index=True)
                if st.button("Guardar corte de sell-out"):
                    data["sellout"] = detail.to_dict("records")
                    save()
            except (ValueError, KeyError, TypeError) as exc:
                st.error(f"Revisa las columnas de sell-out: {exc}")
        if data.get("sellout"):
            retail_data = pd.DataFrame(data["sellout"])
            retail_data["sku"] = retail_data.sku.map(lambda value: ids.get(value, value))
            retail_cut = pd.to_datetime(retail_data.fecha)
            retail_month = retail_data.loc[retail_cut.between(start, end)]
            st.dataframe(retail_month.groupby("sku", as_index=False).agg(Unidades=("unidades", "sum"), Días_con_movimiento=("fecha", "nunique")), hide_index=True)
    with st.expander("Historial de cargas y reportes"):
        st.dataframe(data.get("loads", []), hide_index=True)
        for previous in reversed(data.get("reports", [])):
            st.write(f"{previous['mes']} · corte {previous['corte']} · ${previous['facturacion_usd']:,.2f} · {previous['avance']:.1%}")
            st.dataframe(previous["acciones"], hide_index=True)


KAM_TARGETS = {"Favorita": [203590, 212972, 167581], "TÍA": [28000, 30000, 27000], "Santa María": [1500, 2000, 2500]}
KAM_MONTHS = ["2027-01", "2027-02", "2027-03"]
KAM_FIELDS = {
    "Plan": "mes sku ean producto unidad marca categoria empaque unidades usd",
    "Órdenes": "fecha oc id_linea sku ean unidad unidades comprometida usd",
    "Recepciones": "fecha oc id_linea sku ean unidad unidades",
    "Inventario": "fecha sku ean unidad formato ubicacion unidades",
    "Sell-out": "fecha sku ean unidad formato campaña unidades",
    "Salida CD": "fecha sku ean unidad formato unidades",
    "Alcance": "fecha sku ean unidad formato locales_activos locales_objetivo unidades_mes_local precio confirmado en_plan",
    "Costos": "fecha sku ean unidad costo",
}
KAM_REQUIRED = {
    "Plan": "mes sku producto unidad unidades usd",
    "Órdenes": "fecha oc sku unidades comprometida usd",
    "Recepciones": "fecha oc sku unidades",
    "Inventario": "fecha sku ubicacion unidades",
    "Sell-out": "fecha sku unidades",
    "Salida CD": "fecha sku unidades",
    "Alcance": "fecha sku formato locales_activos locales_objetivo",
    "Costos": "fecha sku costo",
}


def kam_read(file):
    stream = io.BytesIO(file.getvalue())
    kwargs = {"dtype": str, "keep_default_na": False}
    if file.name.lower().endswith(".csv"):
        return pd.read_csv(stream, sep=None, engine="python", **kwargs)
    return pd.read_excel(stream, **kwargs)


def kam_match(sku, ean, unit, catalog):
    sku, ean = rosado_id(sku), str(ean).strip()
    if sku and sku in set(catalog.sku):
        return sku
    candidates = catalog.loc[catalog.ean.eq(ean or sku)] if ean or sku else catalog.iloc[:0]
    if len(candidates) > 1 and unit:
        candidates = candidates.loc[candidates.unidad.map(rosado_label).eq(rosado_label(unit))]
    if len(candidates) == 1:
        return candidates.sku.iloc[0]
    if not len(candidates) and sku.isdecimal() and len(sku) == 8:
        return sku
    return ""


def kam_source_preview(raw, source):
    raw = raw.copy()
    raw.columns = [rosado_label(col).replace(" ", "_") for col in raw.columns]
    required = set(KAM_REQUIRED[source].split())
    missing = required - set(raw)
    if missing:
        raise ValueError("Faltan columnas: " + ", ".join(sorted(missing)))
    rows = []
    for original in raw.to_dict("records"):
        row = {key: str(original.get(key, "")).strip() for key in KAM_FIELDS[source].split()}
        reason = ""
        try:
            if any(not row[key] for key in required):
                raise ValueError("Campos obligatorios vacíos")
            if "fecha" in row:
                row["fecha"] = pd.to_datetime(row["fecha"], errors="raise").date().isoformat()
            if "comprometida" in row:
                row["comprometida"] = pd.to_datetime(row["comprometida"], errors="raise").date().isoformat()
            if "mes" in row:
                row["mes"] = str(pd.Period(row["mes"], freq="M"))
            for key in ("unidades", "usd", "empaque", "costo", "locales_activos", "locales_objetivo", "unidades_mes_local", "precio"):
                if key in row and row[key]:
                    row[key] = rosado_amount(row[key])
                    if not 0 <= row[key] < float("inf"):
                        raise ValueError(f"Valor inválido en {key}")
            row["sku"] = rosado_id(row["sku"])
        except (ValueError, TypeError) as exc:
            reason = str(exc)
        rows.append({**row, "motivo": reason})
    return pd.DataFrame(rows)


def kam_order_balance(orders, invoices, receipts):
    if orders.empty:
        return orders.copy()
    result = orders.copy()
    billed = invoices.loc[invoices.oc.ne("")].groupby(["oc", "sku"]).cantidad.sum()
    received = receipts.groupby(["oc", "sku"]).unidades.sum() if not receipts.empty else {}
    # Reserve each invoiced/received unit once across repeated SKU lines.
    billed_left, received_left = dict(billed), dict(received)
    for idx, row in result.sort_values("fecha").iterrows():
        key = (row.oc, row.sku)
        quantity = row.unidades
        covered = min(quantity, max(0, billed_left.get(key, 0))) if row.sku else 0
        delivered = min(quantity, max(0, received_left.get(key, 0))) if row.sku else 0
        result.loc[idx, "Facturadas"] = covered
        result.loc[idx, "Recibidas"] = delivered if key in received else float("nan")
        result.loc[idx, "Pendientes factura"] = quantity - covered
        result.loc[idx, "Pendiente USD"] = round(row.usd * (quantity - covered) / quantity, 2) if quantity else 0
        billed_left[key] = billed_left.get(key, 0) - covered
        received_left[key] = received_left.get(key, 0) - delivered
    return result


def kam_promotions(account):
    if account != "Favorita":
        return []
    return [
        {"Campaña": "2×1", "Producto": "Dátiles ESY", "SKU": "", "Estado": "Pendiente"},
        {"Campaña": "2×1", "Producto": "Aceite de coco Supermaxi 274 ml", "SKU": "", "Estado": "Pendiente", "Compromiso logístico": "200 cajas reempacadas · SKU y empaque por confirmar"},
        *[{"Campaña": "Comenzando Saludable 2027", "Producto": product, "SKU": "", "Estado": "Pendiente", "Aporte ZICO puntos": 5, "Aporte Favorita solicitado puntos": 5}
          for product in ("Avena ESY · referencia 1", "Avena ESY · referencia 2", "Avena ESY · referencia 3", "Aceite de aguacate 95 ml")],
    ]


def kam_view(account):
    prefix = {"TÍA": "kam_tia", "Favorita": "kam_favorita", "Santa María": "kam_santa_maria"}[account]
    st.title({"TÍA": "KAM DIGITAL – TÍA", "Favorita": "ZICO · Corporación Favorita", "Santa María": "KAM Digital · Santa María"}[account])
    with st.expander("Resumen mensual del cliente"):
        client_monthly_summary(account)
    today = pd.Timestamp.now(tz="America/Guayaquil").tz_localize(None).normalize()
    st.caption("USD sin IVA · Revisión de los lunes a las 09:00, hora de Ecuador")
    data = st.session_state.setdefault(prefix, {})
    targets = data.get("metas", dict(zip(KAM_MONTHS, KAM_TARGETS[account])))
    command_key = prefix + "_command"
    result = browser_store(**st.session_state.get(command_key, {"action": "load", "revision": "initial", "payload": ""}),
                           storage_key=prefix + "-v1", key=prefix + "_store")

    def decode(payload):
        obj = json.loads(payload)
        if not isinstance(obj, dict) or obj.get("account") != account or obj.get("version") != 1:
            raise ValueError("El respaldo corresponde a otro módulo o versión.")
        return obj["data"]

    def save():
        payload = json.dumps({"version": 1, "account": account, "data": data}, ensure_ascii=False, allow_nan=False)
        st.session_state[command_key] = {"action": "save", "revision": uuid.uuid4().hex, "payload": payload}
        st.rerun()

    if isinstance(result, dict) and result.get("action") == "loaded" and not st.session_state.get(prefix + "_loaded"):
        st.session_state[prefix + "_loaded"] = True
        if result.get("payload"):
            try:
                st.session_state[prefix] = decode(result["payload"])
            except (ValueError, KeyError) as exc:
                st.warning(str(exc))
        st.rerun()
    if isinstance(result, dict) and result.get("action") == "error":
        st.error("El navegador no pudo guardar el corte. Descarga un respaldo antes de cerrar.")
    st.caption("Los cortes se guardan en este navegador. Usa Respaldo para recuperarlos en otro equipo. El aislamiento por tablero organiza los datos; los archivos se comparten solo desde una exportación autorizada.")

    def frame(source):
        return pd.DataFrame(data.get(source, []), columns=KAM_FIELDS[source].split())

    plan = frame("Plan")
    if account == "Santa María" and "Plan" not in data:
        plan = pd.DataFrame([
            {"mes": month, "sku": sku, "ean": ean, "producto": name, "unidad": "Unidad", "marca": "Karay",
             "categoria": "Semillas", "empaque": "", "unidades": units, "usd": round(units * price, 2)}
            for sku, ean, name, price in [
                ("13010005", "7862123512630", "Chía Karay 220 g", 2.3142),
                ("13010002", "7862123511107", "Linaza molida Karay 454 g", 1.7290),
            ]
            for month, units in zip(KAM_MONTHS, [371, 495, 618])
        ])
    catalog = plan.drop_duplicates("sku")
    invoice_cols = list(ROSADO_FIELDS) + ["oc", "unidad", "archivo"]
    kam_saved = central_kam_invoices(account, data.get("facturas", []))
    invoices = pd.DataFrame(kam_saved, columns=invoice_cols)
    if not invoices.empty:
        invoices["sku_origen"] = invoices.sku
        invoices["sku"] = [kam_match(sku, "", unit, catalog) for sku, unit in zip(invoices.sku, invoices.unidad)]
    invoices["fecha"] = pd.to_datetime(invoices.fecha)
    cut = invoices.fecha.max()
    orders = frame("Órdenes")
    receipts = frame("Recepciones")
    for source in (orders, receipts):
        if not source.empty:
            source["sku"] = [kam_match(sku, ean, unit, catalog) for sku, ean, unit in zip(source.sku, source.ean, source.unidad)]
            source["oc"] = source.oc.map(canonical_order)
    balance = kam_order_balance(orders, invoices, receipts)
    month = st.selectbox("Mes de análisis", KAM_MONTHS, key=prefix + "_month")
    start = pd.Timestamp(month + "-01")
    end = start + pd.offsets.MonthEnd()
    effective = min(end, cut) if pd.notna(cut) and cut >= start else pd.NaT
    monthly = invoices.loc[invoices.fecha.between(start, end)]
    net = round(float(monthly.subtotal.sum()), 2)
    target = targets[month]
    expected = target * effective.day / end.day if pd.notna(effective) else None
    elapsed = effective.day if pd.notna(effective) else 0
    monday = (cut if pd.notna(cut) else today).normalize()
    monday -= pd.Timedelta(days=monday.dayofweek)
    week_mode = st.selectbox("Semana de revisión", ["Semana del corte", "Semana anterior al corte"])
    if week_mode == "Semana anterior al corte":
        monday -= pd.Timedelta(days=7)
    week_end = monday + pd.Timedelta(days=6)
    week_net = float(invoices.loc[invoices.fecha.between(monday, week_end), "subtotal"].sum())
    quarter = float(invoices.loc[invoices.fecha.between("2027-01-01", "2027-03-31"), "subtotal"].sum())
    pending = balance.loc[balance["Pendientes factura"].gt(0)] if not balance.empty else balance
    in_month = pending.loc[pd.to_datetime(pending.comprometida).between(effective + pd.Timedelta(days=1), end)] if not pending.empty and pd.notna(effective) else pending.iloc[:0]
    pending_usd = float(in_month.get("Pendiente USD", pd.Series(dtype=float)).sum())
    run_rate = net * (end.day - elapsed) / elapsed if elapsed else None
    projection = round(net + max(run_rate, pending_usd), 2) if run_rate is not None else None
    ratio = net / expected if expected else None
    semaforo = "⚪ Pendiente" if ratio is None else "🟢 Verde" if ratio >= 1 else "🟡 Amarillo" if ratio >= .9 else "🔴 Rojo"
    summary = {"Corte factura": cut.date().isoformat() if pd.notna(cut) else None, "Semana desde": monday.date().isoformat(), "Semana hasta": week_end.date().isoformat(),
               "Semana parcial": bool(pd.notna(cut) and monday <= cut < week_end), "Neto semanal": week_net, "Mes": month, "Neto mensual": net,
               "Meta mensual": target, "Meta esperada al corte": expected, "Avance mes": net / target, "Brecha mes": target - net,
               "Ritmo por semana restante": (max(0, target - net) * 7 / (end.day - elapsed)) if 0 < elapsed < end.day else None,
               "Pedidos facturables del mes": pending_usd if not orders.empty else None, "Proyección cierre": projection,
               "Cambio proyección vs plan": projection - target if projection is not None else None,
               "Neto T1": quarter, "Meta T1": sum(targets.values()), "Avance T1": quarter / sum(targets.values()),
               "Brecha T1": sum(targets.values()) - quarter, "Semáforo": semaforo}
    if account != "Favorita":
        summary["Neto día del corte"] = float(invoices.loc[invoices.fecha.eq(cut), "subtotal"].sum())
        summary["Neto año del mes elegido"] = float(invoices.loc[invoices.fecha.dt.year.eq(start.year), "subtotal"].sum())
        units = float(monthly.cantidad.sum())
        summary["Unidades netas mes"] = units
        summary["Precio promedio ponderado"] = net / units if units else None
    date_ceiling = effective if pd.notna(effective) else start
    for label, offset in [("Crecimiento vs periodo anterior", pd.DateOffset(months=1)), ("Crecimiento interanual", pd.DateOffset(years=1))]:
        prior = invoices.loc[invoices.fecha.between(start - offset, date_ceiling - offset)]
        previous = float(prior.subtotal.sum())
        summary[label] = net / previous - 1 if previous and elapsed else None

    scoped_plan = plan.loc[plan.mes.eq(month)]
    sales = monthly.loc[monthly.sku.ne("")].groupby("sku").agg(real=("subtotal", "sum"), facturadas=("cantidad", "sum"), ultima=("fecha", "max"))
    all_skus = sorted(set(catalog.sku) | set(invoices.loc[invoices.sku.ne(""), "sku"]))
    portfolio = pd.DataFrame({"sku": pd.Series(all_skus, dtype=object)}).merge(catalog[["sku","ean","producto","unidad","marca","categoria","empaque"]], on="sku", how="left")
    portfolio = portfolio.merge(scoped_plan[["sku","usd","unidades"]], on="sku", how="left").merge(sales.reset_index(), on="sku", how="left")
    portfolio["producto"] = portfolio.producto.fillna(portfolio.sku)
    for col in ("real", "facturadas"):
        portfolio[col] = pd.to_numeric(portfolio[col], errors="coerce").fillna(0)
    planned_usd = pd.to_numeric(portfolio.usd, errors="coerce")
    planned_units = pd.to_numeric(portfolio.unidades, errors="coerce")
    portfolio["Brecha USD"] = planned_usd - portfolio.real
    portfolio["Brecha unidades"] = planned_units - portfolio.facturadas
    portfolio["Cumplimiento"] = portfolio.real / planned_usd.where(planned_usd.ne(0))
    portfolio["Precio neto efectivo"] = portfolio.real / portfolio.facturadas.where(portfolio.facturadas.ne(0))
    portfolio["Proyección USD"] = portfolio.real * end.day / elapsed if elapsed else float("nan")
    portfolio["Desviación mes cerrado"] = (portfolio.real - planned_usd) / planned_usd.where(planned_usd.ne(0)) if elapsed == end.day else float("nan")
    portfolio["Desviación supera ±12%"] = portfolio["Desviación mes cerrado"].abs().gt(.12) if elapsed == end.day else None
    planned_price = planned_usd / planned_units.where(planned_units.ne(0))
    portfolio["Efecto volumen USD"] = (portfolio.facturadas - planned_units) * planned_price
    portfolio["Efecto precio USD"] = portfolio.real - portfolio.facturadas * planned_price
    if not balance.empty:
        portfolio["Unidades pedidas"] = portfolio.sku.map(balance.groupby("sku").unidades.sum())
        portfolio["Último pedido"] = portfolio.sku.map(balance.groupby("sku").fecha.max())
        portfolio["Días desde último pedido"] = (today - pd.to_datetime(portfolio["Último pedido"])).dt.days
        observed = balance.loc[balance.Recibidas.notna()]
        delivered = observed.groupby("sku")[["Recibidas", "unidades"]].sum()
        portfolio["Fill rate entrega"] = portfolio.sku.map(delivered.Recibidas / delivered.unidades.where(delivered.unidades.ne(0)))
    costs = frame("Costos")
    if not costs.empty and elapsed:
        cost_by_sku = costs.loc[costs.fecha.le(effective.date().isoformat())].sort_values("fecha").drop_duplicates("sku", keep="last").set_index("sku").costo
        portfolio["Costo unitario"] = portfolio.sku.map(cost_by_sku)
        portfolio["Margen bruto USD"] = portfolio.real - portfolio.facturadas * portfolio["Costo unitario"]
        portfolio["Margen bruto %"] = portfolio["Margen bruto USD"] / portfolio.real.where(portfolio.real.ne(0))
    stock = frame("Inventario")
    if not stock.empty:
        latest_stock = stock.sort_values("fecha").drop_duplicates(["sku", "ubicacion", "formato"], keep="last")
        zico = latest_stock.loc[latest_stock.ubicacion.map(rosado_label).isin({"zico", "stock zico"})]
        stock_by_sku = zico.groupby("sku").unidades.sum()
        portfolio["Stock ZICO"] = portfolio.sku.map(stock_by_sku)
        portfolio["Bloqueo comprobado"] = portfolio["Stock ZICO"].map(lambda value: "Stock ZICO cero" if value == 0 else "Stock ZICO sin dato" if pd.isna(value) else "")
        summary["SKU con stock ZICO cero"] = int(portfolio["Stock ZICO"].eq(0).sum()) if not zico.empty else None
    else:
        summary["SKU con stock ZICO cero"] = None
    coverage_source = frame("Alcance")
    if not coverage_source.empty:
        recent_coverage = coverage_source.sort_values("fecha").drop_duplicates(["sku", "formato"], keep="last")
        portfolio["Locales activos informados"] = portfolio.sku.map(recent_coverage.groupby("sku").locales_activos.sum())
    portfolio["Acción"] = portfolio["Brecha USD"].map(lambda gap: "Revisar reposición y precio" if pd.notna(gap) and gap > 0 else "Mantener seguimiento")
    search = st.text_input("Buscar producto, SKU, EAN o marca", key=prefix + "_search").strip()
    shown = portfolio
    if search:
        mask = portfolio[["sku","ean","producto","marca","categoria"]].fillna("").astype(str).apply(lambda column: column.str.contains(search, case=False, regex=False)).any(axis=1)
        shown = portfolio.loc[mask]

    review, inputs, products, inventory, trade, management, exports = st.tabs([
        "Reporte KAM – TÍA" if account == "TÍA" else "Revisión del lunes", "Fuentes", "Portafolio e histórico",
        "Inventario y alcance", "Promociones", "Compromisos", "Respaldo y exportación",
    ])
    with inputs:
        st.subheader("Fuentes y cortes")
        shared_sources = [
            {"fuente": "Carga general PDF", "archivo": name, "corte": max(row["fecha"] for row in kam_saved if row.get("archivo") == name)}
            for name in sorted({row["archivo"] for row in kam_saved if row.get("id_linea", "").startswith("pdf:")})
        ]
        st.dataframe([*data.get("sources", []), *shared_sources], hide_index=True)
        if account == "Santa María":
            with st.expander("Editar metas y forecast de Santa María"):
                edited_goals = {period: st.number_input(period, min_value=0.01, value=float(targets[period])) for period in KAM_MONTHS}
                editable_plan = plan.assign(precio_neto=pd.to_numeric(plan.usd) / pd.to_numeric(plan.unidades).replace(0, float("nan")))
                if "Plan" not in data:
                    editable_plan["precio_neto"] = editable_plan.sku.map({"13010005": 2.3142, "13010002": 1.7290})
                draft = st.data_editor(editable_plan, hide_index=True, disabled=["usd"], column_config={"sku": st.column_config.TextColumn(), "ean": st.column_config.TextColumn()})
                if st.button("Guardar metas y forecast"):
                    draft["usd"] = (draft.unidades * draft.precio_neto).round(2)
                    data["metas"] = edited_goals
                    data["Plan"] = json.loads(draft.drop(columns="precio_neto").to_json(orient="records"))
                    save()
        source = st.selectbox("Tipo de archivo", ["Facturas", *KAM_FIELDS])
        if source != "Facturas":
            st.caption("Columnas admitidas: " + ", ".join(KAM_FIELDS[source].split()))
            st.download_button("Descargar plantilla CSV", ",".join(KAM_FIELDS[source].split()) + "\n", file_name=f"{source}.csv")
        file = st.file_uploader("Archivo Excel o CSV", type=["xlsx", "csv"], key=f"{prefix}_{source}")
        if file:
            try:
                raw = kam_read(file)
                if source == "Facturas":
                    aliases = {**ROSADO_FIELDS, "oc": ("oc","orden de compra","purchase order"), "unidad": ("unidad","presentacion","unidad de venta")}
                    options = [""] + list(raw)
                    field_columns = st.columns(3)
                    mapping = {}
                    for idx, (field, equivalents) in enumerate(aliases.items()):
                        match = next((col for col in raw if rosado_label(col) in equivalents), "")
                        mapping[field] = field_columns[idx % 3].selectbox(field, options, index=options.index(match), key=f"{prefix}_col_{field}")
                    mandatory = set(ROSADO_FIELDS) - {"id_linea"}
                    if not all(mapping[key] for key in mandatory):
                        st.info("Selecciona las columnas de Odoo. ID de línea, OC y unidad de venta son opcionales.")
                    elif not raw.empty:
                        preview = rosado_invoice_preview(raw, mapping, kam_saved, account)
                        is_valid = preview.resultado.eq("Válida")
                        unmatched = is_valid & pd.Series([not kam_match(sku, "", unit, catalog) for sku, unit in zip(preview.sku, preview.unidad)], index=preview.index)
                        preview.loc[unmatched, "resultado"] = "Sin cruce"
                        st.write(preview.resultado.value_counts().to_dict())
                        st.dataframe(preview, hide_index=True)
                        ids_batch = list(file_signature(file)[1:])
                        repeated = any(row.get("id_archivo") == ids_batch and row["fuente"] == source for row in data.get("sources", []))
                        if st.button("Confirmar facturación", disabled=repeated or not is_valid.any()):
                            accepted = preview.loc[is_valid, invoice_cols[:-1]].assign(archivo=file.name)
                            accepted["oc"] = accepted.oc.map(canonical_order)
                            data.setdefault("facturas", []).extend(accepted.to_dict("records"))
                            data.setdefault("sources", []).append({"fuente": source, "archivo": file.name, "corte": accepted.fecha.max(), "id_archivo": ids_batch})
                            save()
                else:
                    preview = kam_source_preview(raw, source)
                    if not preview.empty:
                        valid = preview.loc[preview.motivo.eq("")].drop(columns="motivo")
                        previous = frame(source)
                        combined = pd.concat([previous, valid], ignore_index=True).drop_duplicates()
                        keys = {"Plan": ["mes","sku"], "Órdenes": ["oc","id_linea"], "Recepciones": ["oc","id_linea"]}.get(source)
                        conflicts = bool(keys and combined.loc[combined[keys[-1]].ne("")].duplicated(keys).any())
                        st.write({"Nuevos": max(0, len(combined)-len(previous)), "Duplicados": len(valid)+len(previous)-len(combined), "Rechazados": len(preview)-len(valid)})
                        st.dataframe(preview, hide_index=True)
                        blocked = valid.empty or len(valid) != len(preview) or conflicts
                        if source == "Plan":
                            candidate = valid if account == "Favorita" else pd.concat([plan.loc[~plan.mes.isin(valid.mes)], valid]).drop_duplicates()
                            totals = candidate.groupby("mes").usd.sum().round(2)
                            st.dataframe(pd.DataFrame({"Meta cadena": targets, "Total productos": totals}).assign(Diferencia=lambda t: t["Total productos"] - t["Meta cadena"]), hide_index=False)
                            blocked |= bool(candidate.duplicated(["mes","sku"]).any())
                            if account == "Favorita":
                                blocked |= bool(any(candidate.loc[candidate.mes.eq(m), "sku"].nunique() != 112 or totals.get(m) != target_value for m, target_value in targets.items()))
                                st.caption("El plan aprobado requiere 112 SKU por mes y totales conciliados al centavo.")
                            authorized = st.checkbox("Autorizo guardar esta versión del presupuesto original")
                            blocked |= not authorized
                            combined = candidate
                        if conflicts:
                            st.warning("Hay líneas con la misma clave y valores distintos. Corrige el archivo antes de guardar.")
                        if st.button("Confirmar fuente", disabled=blocked or (source != "Plan" and len(combined) == len(previous))):
                            if source == "Plan" and not previous.empty:
                                data.setdefault("versiones del plan", []).append({"fecha": today.date().isoformat(), "filas": data[source]})
                            data[source] = combined.to_dict("records")
                            data.setdefault("sources", []).append({"fuente": source, "archivo": file.name, "corte": valid["fecha" if "fecha" in valid else "mes"].max()})
                            save()
            except (ValueError, KeyError, TypeError, OSError) as exc:
                st.error(f"Revisa el archivo. {exc}")

    with review:
        st.subheader("Pedidos abiertos y venta en riesgo")
        if pending.empty:
            st.info("Sin pedidos abiertos identificados en las fuentes cargadas.")
        else:
            st.dataframe(pending, hide_index=True)
        if not balance.empty:
            observed = balance.loc[balance.Recibidas.notna()]
            if observed.empty:
                st.metric("Avance de facturación de pedidos", f"{balance.Facturadas.sum() / balance.unidades.sum():.1%}" if balance.unidades.sum() else "—")
            else:
                st.metric("Fill rate de entrega · líneas con recepción", f"{observed.Recibidas.sum() / observed.unidades.sum():.1%}" if observed.unidades.sum() else "—")
                st.caption(f"{len(observed)} de {len(balance)} líneas tienen recepción identificada.")
        st.subheader("Cómo vamos")
        cards = st.columns(4)
        for card, label, value in zip(cards, ["Neto semanal", "Neto mensual", "Avance al corte", "Proyección cierre"], [week_net if pd.notna(cut) else None, net if elapsed else None, ratio, projection]):
            card.metric(label, f"{value:.1%}" if label == "Avance al corte" and value is not None else f"${value:,.2f}" if value is not None else "Pendiente")
        st.write(semaforo)
        st.caption("Meta al corte prorrateada por días calendario. Proyección = facturación más el mayor entre ritmo restante y OC confirmadas pendientes con fecha del mes. Las OC no se vuelven a sumar al ritmo.")
        if summary["Semana parcial"]:
            st.info("La semana del corte es parcial. Las comparaciones usan fechas equivalentes.")
        st.dataframe(pd.DataFrame([summary]), hide_index=True)
        if pd.notna(cut):
            trend = invoices.loc[invoices.fecha.between(monday - pd.Timedelta(days=21), week_end)].copy()
            if not trend.empty:
                trend["Semana"] = trend.fecha - pd.to_timedelta(trend.fecha.dt.dayofweek, unit="D")
                st.bar_chart(trend.groupby("Semana").subtotal.sum())
        comparison = pd.DataFrame({"USD": [target, net if elapsed else None, projection]}, index=["Presupuesto", "Facturación", "Proyección"])
        st.bar_chart(comparison)
        st.subheader("Qué nos falta")
        gaps = portfolio.sort_values("Brecha USD", ascending=False).loc[lambda t: t["Brecha USD"].gt(0)].head(10)
        st.dataframe(gaps, hide_index=True)
        if plan.empty:
            st.warning("Falta el presupuesto aprobado por SKU. Las metas de cadena ya están configuradas.")
        elif scoped_plan.empty or round(float(scoped_plan.usd.sum()), 2) != target:
            st.warning("El presupuesto por producto del mes requiere conciliación con la meta de cadena.")
        if elapsed and ratio is not None and ratio < .9:
            st.warning("Facturación por debajo del 90 % del presupuesto esperado al corte.")
        if pd.notna(cut) and (today - cut.normalize()).days > 7:
            st.warning("El último corte de facturación tiene más de siete días.")
        credits = monthly.loc[monthly.tipo.eq("Nota de crédito")]
        if not credits.empty:
            st.caption(f"Notas de crédito en el mes: {credits.documento.nunique()} · ${credits.subtotal.sum():,.2f} netos.")
        no_cross = invoices.loc[invoices.sku.eq("")]
        if not no_cross.empty:
            st.warning(f"{len(no_cross)} líneas sin cruce · ${no_cross.subtotal.sum():,.2f} netos. Están incluidas en la venta de cadena.")
            st.dataframe(no_cross, hide_index=True)
        priority = gaps.sku.tolist()
        first = priority[0] if priority else "SKU de mayor brecha, por identificar"
        second = priority[1] if len(priority) > 1 else "OC abierta de mayor saldo"
        third = priority[2] if len(priority) > 2 else "Referencias pendientes de conciliar"
        actions = [
            {"Prioridad": 1, "SKU u OC": first, "Acción": "Confirmar reposición y fecha de factura", "Responsable": "Diego Vinueza", "Indicador": "Unidades confirmadas"},
            {"Prioridad": 2, "SKU u OC": second, "Acción": "Resolver bloqueo de despacho o recepción", "Responsable": "Logística", "Indicador": "Unidades recibidas y OC conciliada"},
            {"Prioridad": 3, "SKU u OC": third, "Acción": "Validar precio neto, presentación y cobertura", "Responsable": "Diego y Trade", "Indicador": "SKU con datos validados"},
        ]
        for action in actions:
            action["Fecha límite"] = (today + pd.Timedelta(days=2)).date().isoformat()
            action["Impacto unidades y USD"] = "Pendiente de confirmar volumen incremental y precio neto"
        st.subheader("Tres acciones priorizadas")
        st.dataframe(actions, hide_index=True)
        decision = "Gerencia General: priorizar la confirmación de reposición de " + first + " y validar su fecha de facturación."
        st.write(decision)
        if st.button("Guardar revisión del lunes"):
            data.setdefault("revisiones", []).append({"fecha": today.date().isoformat(), "resumen": summary, "acciones": actions, "decisión": decision})
            save()

    with products:
        st.dataframe(shown, hide_index=True)
        st.download_button("Exportar portafolio CSV", shown.to_csv(index=False).encode("utf-8-sig"), f"{prefix}-portafolio.csv")
        st.subheader("Top 10 ventas por SKU")
        top = shown.sort_values("real", ascending=False).head(10)
        if not top.empty:
            st.bar_chart(top.set_index("sku").real)
        st.subheader("Histórico")
        st.dataframe(invoices, hide_index=True)
        from_date = st.date_input("Desde", start.date())
        to_date = st.date_input("Hasta", end.date())
        product = st.selectbox("SKU histórico", ["Todos", *all_skus])
        frequency = st.selectbox("Agrupación", ["D", "W-SUN", "M", "Q", "Y"], format_func=lambda f: dict(zip(["D","W-SUN","M","Q","Y"], ["Diaria","Semanal","Mensual","Trimestral","Anual"]))[f])
        history = invoices.loc[invoices.fecha.between(pd.Timestamp(from_date), pd.Timestamp(to_date))]
        if product != "Todos":
            history = history.loc[history.sku.eq(product)]
        if not history.empty:
            history = history.groupby(history.fecha.dt.to_period(frequency).astype(str)).agg(Unidades=("cantidad","sum"), Neto=("subtotal","sum"))
            history["Precio ponderado"] = history.Neto / history.Unidades.where(history.Unidades.ne(0))
            st.line_chart(history.Neto)
            st.dataframe(history)
        st.subheader("Proyecciones y supuestos")
        st.caption("Presupuesto aprobado y proyecciones se registran por separado.")
        base = st.number_input("Venta base estimada USD", min_value=0., value=float(max(0, projection or 0)))
        additional = st.number_input("Venta incremental USD fuera del plan", min_value=0.)
        assumption = st.text_input("Supuestos y evidencia")
        if st.button("Registrar proyección", disabled=not assumption):
            data.setdefault("proyecciones", []).append({"fecha": today.date().isoformat(), "mes": month, "base": base, "incremental": additional, "total": base+additional, "vs_plan": base+additional-target, "supuesto": assumption})
            save()
        st.dataframe(data.get("proyecciones", []), hide_index=True)
        if account != "Santa María":
            st.caption(f"Meta incremental anual: ${140000 if account == 'Favorita' else 70000:,.0f}. Comparación pendiente de conciliar la base anual.")

    with inventory:
        fmt = st.selectbox("Formato de tienda", ["Todos", "Supermaxi", "Megamaxi", "Gran Akí", "Super Akí", "Despensas Akí"])
        retail = frame("Sell-out")
        for key in ("Inventario", "Sell-out", "Salida CD", "Alcance", "Costos"):
            records = frame(key)
            if fmt != "Todos" and "formato" in records:
                records = records.loc[records.formato.map(rosado_label).eq(rosado_label(fmt))]
            st.subheader(key)
            if records.empty:
                st.info("Pendiente de fuente.")
                continue
            if key in {"Inventario","Sell-out","Salida CD"}:
                records["Cajas"] = records.unidades / records.sku.map(pd.to_numeric(catalog.set_index("sku").empaque, errors="coerce")).replace(0, float("nan"))
            if key in {"Sell-out", "Salida CD"}:
                dates = pd.to_datetime(records.fecha)
                records["Semana"] = dates.dt.to_period("W-SUN").astype(str)
                records["Mes"] = dates.dt.to_period("M").astype(str)
                for grain in ("Semana", "Mes"):
                    grouped = records.groupby(grain)[["unidades", "Cajas"]].sum(min_count=1)
                    st.dataframe(grouped)
            if key == "Alcance":
                units = pd.to_numeric(records.unidades_mes_local, errors="coerce")
                price = pd.to_numeric(records.precio, errors="coerce")
                extra = (records.locales_objetivo - records.locales_activos).clip(lower=0)
                records["Locales pendientes"] = extra
                records["Cobertura"] = records.locales_activos / records.locales_objetivo.where(records.locales_objetivo.ne(0))
                records["Potencial mensual USD"] = extra * units * price
                records["Potencial anual USD"] = records["Potencial mensual USD"] * 12
            st.dataframe(records, hide_index=True)
        st.caption("Inventario con valor cero y ausencia de registros se muestran por separado. Las cajas requieren factor de empaque.")
        if account == "TÍA":
            extra = st.number_input("Locales adicionales", min_value=0)
            velocity = st.number_input("Unidades mensuales por local", min_value=0.)
            price = st.number_input("Precio neto por unidad", min_value=0.)
            st.metric("Simulación mensual", f"${extra * velocity * price:,.2f}")

    with trade:
        promo_columns = ["Campaña","SKU","EAN","Producto","Desde","Hasta","Formato","PVP","Descuento al público","Aporte ZICO puntos","Aporte Favorita solicitado puntos","Estado","Compromiso logístico"]
        promotions = pd.DataFrame(data.get("promociones", kam_promotions(account)), columns=promo_columns)
        promotions[["SKU", "EAN"]] = promotions[["SKU", "EAN"]].fillna("").astype(str)
        edited = st.data_editor(promotions, key=prefix + "_promo_editor", hide_index=True, num_rows="dynamic", column_config={"SKU": st.column_config.TextColumn(), "EAN": st.column_config.TextColumn()})
        if st.button("Guardar promociones"):
            data["promociones"] = json.loads(edited.to_json(orient="records"))
            save()
        for promo in promotions.to_dict("records"):
            sku = str(promo["SKU"] or "")
            since, until = pd.to_datetime([promo["Desde"],promo["Hasta"]], errors="coerce")
            if sku and pd.notna(since) and pd.notna(until) and since <= until:
                span = until - since + pd.Timedelta(days=1)
                lines = invoices.loc[invoices.sku.eq(sku)]
                st.write(promo["Campaña"], sku)
                st.dataframe(pd.DataFrame([{"Periodo": name, "Unidades sell-in": subset.cantidad.sum(), "Neto": subset.subtotal.sum()} for name, a, b in [("Antes",since-span,since-pd.Timedelta(days=1)),("Durante",since,until),("Después",until+pd.Timedelta(days=1),until+span)] for subset in [lines.loc[lines.fecha.between(a,b)]]]), hide_index=True)
        st.caption("Venta incremental y contribución permanecen pendientes hasta documentar base comparable, aportes y costos.")
        if account == "Favorita":
            st.subheader("Decisión Omegasol")
            ref = st.selectbox("Presentación", ["450 g · 7862123516102 · 12 unidades/caja", "840 ml · 7862123516133 · 6 unidades/caja"])
            base_units = st.number_input("Unidades de venta base comparables", min_value=0.)
            unit_price = st.number_input("Precio neto habitual USD", min_value=0.)
            cost = st.number_input("Costo unitario USD", min_value=0.)
            contribution = st.number_input("Aporte ZICO por unidad USD", min_value=0.)
            promo_margin = unit_price - cost - contribution
            extra = base_units * contribution / promo_margin if base_units > 0 and cost > 0 and contribution > 0 and promo_margin > 0 else None
            st.dataframe([{"Alternativa": "Reponer", "Evidencia": "Confirmar stock en tienda, cobertura y sell-out"}, {"Alternativa": "Piloto", "Evidencia": "Definir tiendas comparables y medir rotación"}, {"Alternativa": "Promoción", "Evidencia": f"Requiere {extra:,.0f} unidades adicionales para cubrir el aporte sobre la base" if extra else "Completar base, costo y aporte con margen promocional positivo"}], hide_index=True)

    with management:
        week = monday.date().isoformat()
        st.caption(f"Compromisos de la semana del {week}. Los pendientes anteriores se conservan en el historial.")
        columns = ["SKU u OC","Problema","Acción","Responsable","Creación","Fecha límite","Indicador","Impacto esperado","Estado","Evidencia","Comentarios"]
        commits = data.setdefault("compromisos", {})
        defaults = [{**{key: "" for key in columns}, **{key: item[key] for key in ("SKU u OC","Acción","Responsable","Fecha límite","Indicador")}, "Creación": today.date().isoformat(), "Estado": "Pendiente", "Impacto esperado": item["Impacto unidades y USD"]} for item in actions]
        commitments = st.data_editor(pd.DataFrame(commits.get(week, defaults), columns=columns), key=f"{prefix}_commitments_{week}", hide_index=True, num_rows="fixed")
        if st.button("Guardar los tres compromisos", disabled=len(commitments) != 3):
            commits[week] = json.loads(commitments.to_json(orient="records"))
            save()
        for past_week, entries in sorted(commits.items(), reverse=True):
            if past_week != week:
                st.write(past_week)
                st.dataframe(entries, hide_index=True)
        st.dataframe(data.get("revisiones", []), hide_index=True)
        if account == "Santa María":
            st.subheader("CRM comercial")
            crm_cols = ["Contacto","Tipo","Asunto","Responsable","Próximo seguimiento","Estado","Documento","Comentarios"]
            crm = st.data_editor(pd.DataFrame(data.get("CRM", [{"Contacto":"Sergio","Tipo":"Contacto","Estado":"Pendiente de validar datos"}]), columns=crm_cols), num_rows="dynamic", hide_index=True)
            if st.button("Guardar CRM"):
                data["CRM"] = json.loads(crm.to_json(orient="records"))
                save()
            st.subheader("Matriz de oportunidades")
            opportunities_cols = ["ID","Oportunidad","Producto","Venta potencial mensual","Venta potencial anual","Rentabilidad esperada","Responsable","Estado","Fecha límite","Próxima acción"]
            opportunities = st.data_editor(pd.DataFrame(data.get("Oportunidades", []), columns=opportunities_cols), num_rows="dynamic", hide_index=True,
                column_config={"Estado": st.column_config.SelectboxColumn(options=["Identificada","Presentada","En negociación","Aprobada","Facturada","Descartada"])})
            if st.button("Guardar oportunidades"):
                ids_opp = opportunities.ID.fillna("").astype(str).str.strip()
                if ids_opp.eq("").any() or ids_opp.duplicated().any():
                    st.error("Cada oportunidad debe tener un ID único.")
                else:
                    data["Oportunidades"] = json.loads(opportunities.to_json(orient="records"))
                    save()

    with exports:
        st.subheader("Exportar información para KAM Digital")
        portfolio_rows = json.loads(portfolio.to_json(orient="records", date_format="iso"))
        export_tables = {"Resumen": [summary], "Portafolio": portfolio_rows, "Acciones": actions, "Pedidos conciliados": json.loads(balance.to_json(orient="records")), **{key: data.get(key, []) for key in ["facturas", "Plan", "Órdenes", "Recepciones", "Inventario", "Sell-out", "Salida CD", "Alcance", "Costos", "promociones", "proyecciones", "sources", "revisiones"]}, "Compromisos": [{"semana": key, **row} for key, rows in data.get("compromisos", {}).items() for row in rows]}
        export_tables["Plan"] = json.loads(plan.to_json(orient="records"))
        export_tables["facturas"] = kam_saved
        export_tables["sources"] = [*data.get("sources", []), *shared_sources]
        export_tables.update({key: data[key] for key in ("CRM", "Oportunidades") if key in data})
        payload = json.dumps({"version": 1, "account": account, "data": data, "corte consolidado": export_tables}, ensure_ascii=False)
        st.download_button("Exportar información para KAM Digital · JSON", payload, f"{prefix}.json", mime="application/json")
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            for sheet, rows in export_tables.items():
                excel = pd.DataFrame(rows)
                excel = excel.apply(lambda column: column.map(lambda value: "'" + value if isinstance(value, str) and value.startswith(("=", "+", "-", "@")) else value))
                excel.to_excel(writer, sheet_name=sheet[:31], index=False)
        st.download_button("Exportar información para KAM Digital · Excel", buffer.getvalue(), f"{prefix}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.caption("Para consultar desde ChatGPT, descarga el JSON o Excel de esta cuenta y adjúntalo en tu chat autorizado.")
        backup = st.file_uploader("Recuperar un respaldo JSON de esta cuenta", type="json", key=prefix + "_backup")
        if backup:
            try:
                restored = decode(backup.getvalue())
                if not isinstance(restored, dict):
                    raise ValueError("El respaldo no contiene un corte válido.")
                st.caption(f"El respaldo contiene {len(restored.get('facturas', []))} líneas de factura. Al confirmar, reemplazará el corte de esta cuenta en este navegador.")
                if st.checkbox("Confirmo reemplazar este corte con el respaldo") and st.button("Recuperar respaldo"):
                    data.clear()
                    data.update(restored)
                    save()
            except (ValueError, TypeError, KeyError) as exc:
                st.error(str(exc))


def central_invoice_account(customer, ruc):
    name = rosado_label(customer)
    compact = name.replace(" ", "")
    if ruc == "0990004196001" or compact in {"corporacionelrosado", "corporacionelrosadosa"}:
        return "El Rosado"
    if ruc == "0990017514001" or compact in {"tia", "tiendasindustrialesasociadastiasa", "tiendasindustrialesasociadassa", "tiendasindustrialasociadastiasa"}:
        return "TÍA"
    if compact in {"corporacionfavorita", "corporacionfavoritaca"}:
        return "Favorita"
    if compact in {"megasantamaria", "megasantamariasa"}:
        return "Santa María"
    return ""


def central_pdf_preview(files, saved):
    existing = {(doc["kind"], doc["invoice"]): doc for doc in saved}
    preview, accepted = [], []
    for file in files:
        try:
            parsed = read_pdf(file, audit=True)
        except Exception as exc:
            preview.append({"Archivo": file.name, "Resultado": "Revisar", "Motivo": str(exc)})
            continue
        if not parsed:
            preview.append({"Archivo": file.name, "Resultado": "Revisar", "Motivo": "No se detectaron documentos legibles."})
        for doc in parsed:
            net = round(sum(line["net_sales"] for line in doc["lines"]), 2)
            expected = doc.pop("expected_net")
            account = central_invoice_account(doc["customer"], doc["buyer_tax"])
            key = (doc["kind"], doc["invoice"])
            reason = ""
            if not doc["company"]:
                reason = "Emisor distinto de ZICO o RUC emisor no identificado."
            elif doc["voided"]:
                reason = "El PDF indica que el documento está anulado, cancelado o en borrador."
            elif not doc["customer"] or not (account or doc["buyer_tax"]):
                reason = "Comprador no identificado con certeza."
            elif not doc["kind"] or not doc["lines"] or expected is None or round(abs(net) - abs(expected), 2) != 0:
                reason = "El tipo, las líneas o el subtotal sin IVA requieren revisión."
            doc.update(account=account, archivo=file.name)
            for line in doc["lines"]:
                line["date"] = line["date"].date().isoformat()
                if doc["kind"] == "Nota de crédito":
                    line["quantity"] = -abs(line["quantity"])
                    line["net_sales"] = -abs(line["net_sales"])
            previous = existing.get(key)
            status = "Revisar" if reason else "Nueva"
            if previous and not reason:
                identity = lambda item: sorted((line["date"], line["code"], line["quantity"], line["net_sales"]) for line in item["lines"])
                if identity(previous) == identity(doc) and previous["buyer_tax"] == doc["buyer_tax"]:
                    status, reason = "Duplicada", "Documento ya incluido"
                else:
                    status, reason = "Revisar", "El mismo número de documento tiene un comprador o líneas distintos."
            if status == "Nueva":
                existing[key] = doc
                accepted.append(doc)
            preview.append({"Archivo": file.name, "Página": doc["start_page"], "Documento": doc["invoice"],
                            "Empresa": doc["company"], "Cliente": doc["customer"], "Tablero": account or "Control comercial",
                            "OC": doc["purchase_order"], "Neto sin IVA": round(sum(line["net_sales"] for line in doc["lines"]), 2) if doc["lines"] else None,
                            "Resultado": status, "Motivo": reason})
    return preview, accepted


def central_kam_invoices(account, local):
    documents = [doc for doc in st.session_state.get("central_invoice_documents", []) if doc["account"] == account]
    known = {(doc["kind"], doc["invoice"]) for doc in documents}
    combined = [row for row in local if (row["tipo"], kam_document_number(row["documento"])) not in known]
    for doc in documents:
        for index, line in enumerate(doc["lines"], 1):
            combined.append({
                "fecha": line["date"], "tipo": doc["kind"], "documento": doc["invoice"], "estado": "Publicado",
                "cliente": doc["customer"], "empresa": doc["company"], "sku": line["code"], "cantidad": line["quantity"],
                "subtotal": line["net_sales"], "id_linea": f"pdf:{doc['kind']}:{doc['invoice']}:{index}",
                "oc": doc["purchase_order"], "unidad": "", "archivo": doc["archivo"],
            })
    return combined


def central_operational_invoices(existing, company, period=None):
    if company != "ZICO":
        return existing
    rows = [
        {**line, "invoice": doc["invoice"] if doc["kind"] == "Factura" else f"NC {doc['invoice']}",
         "purchase_order": doc["purchase_order"], "archivo": doc["archivo"]}
        for doc in st.session_state.get("central_invoice_documents", []) for line in doc["lines"]
    ]
    if not rows:
        return existing
    shared = pd.DataFrame(rows)
    shared["date"] = pd.to_datetime(shared.date)
    if period is not None:
        shared = shared.loc[shared.date.dt.to_period("M").eq(period)]
    def invoice_key(value):
        label = str(value).strip()
        return ("NC" if label.upper().startswith("NC ") else "Factura", kam_document_number(label))
    shared_keys = set(shared.invoice.map(invoice_key))
    return pd.concat([existing.loc[~existing["invoice"].map(invoice_key).isin(shared_keys)], shared], ignore_index=True)


def save_central_invoice_store(documents, closures):
    revision = uuid.uuid4().hex
    content = {"documents": documents, "closures": closures}
    payload = base64.b64encode(zlib.compress(json.dumps(content, ensure_ascii=False).encode())).decode()
    st.session_state.central_invoice_documents = documents
    st.session_state.central_client_closures = closures
    st.session_state.central_pdf_saved_revision = revision
    st.session_state.central_pdf_command = {"action": "save", "revision": revision, "payload": payload}
    st.rerun()


def client_monthly_summary(account=None):
    scope = account or "general"
    documents = st.session_state.get("central_invoice_documents", [])
    closures = st.session_state.get("central_client_closures", {})
    draft = []
    for doc in documents:
        client = doc["account"] or doc["customer"]
        if account and client != account:
            continue
        for line in doc["lines"]:
            draft.append({
                "Cliente": client, "Identificador cliente": doc["account"] or doc["buyer_tax"] or client,
                "Mes": line["date"][:7], "Fecha": line["date"], "Documento": doc["invoice"],
                "Tipo": doc["kind"], "OC": doc["purchase_order"], "SKU": line["code"],
                "Unidades": line["quantity"], "Neto USD": line["net_sales"], "Archivo": doc["archivo"],
            })
    frozen = [row for entries in closures.values() for row in entries if not account or row["Cliente"] == account]
    latest_names = {row["Identificador cliente"]: row["Cliente"] for row in frozen + draft}
    st.caption("Fuente: facturas PDF confirmadas en Carga general · ZICO. Los cierres quedan guardados en este navegador.")
    if not latest_names:
        st.info("Carga y confirma las facturas en «Carga general de facturas PDF» para ver el primer resumen del cliente.")
        return
    client_id = st.selectbox("Cliente", sorted(latest_names, key=lambda key: latest_names[key]), format_func=latest_names.get, key=f"client_month_name_{scope}") if not account else next(iter(latest_names))
    months = sorted({row["Mes"] for row in frozen + draft if row["Identificador cliente"] == client_id}, reverse=True)
    month = st.selectbox("Mes", months, key=f"client_month_period_{scope}")
    snapshot_key = f"{client_id}:{month}"
    closed = snapshot_key in closures
    rows = closures[snapshot_key] if closed else [
        row for row in draft if row["Identificador cliente"] == client_id and row["Mes"] == month
    ]
    detail = pd.DataFrame(rows)
    if detail.empty:
        return
    st.caption(f"{'Cierre guardado' if closed else 'Borrador mensual'} · Última factura o nota de crédito del corte: {detail.Fecha.max()}")
    billed = detail.loc[detail.Tipo.eq("Factura")]
    credits = detail.loc[detail.Tipo.eq("Nota de crédito")]
    a, b, c = st.columns(3)
    a.metric("Facturas sin IVA", f"${billed['Neto USD'].sum():,.2f}")
    b.metric("Notas de crédito", f"${abs(credits['Neto USD'].sum()):,.2f}")
    c.metric("Venta neta sin IVA", f"${detail['Neto USD'].sum():,.2f}")
    product_summary = detail.groupby("SKU", as_index=False).agg(
        Unidades=("Unidades", "sum"), Neto_sin_IVA=("Neto USD", "sum"),
    ).sort_values("Neto_sin_IVA", ascending=False)
    st.subheader("Venta por producto")
    st.dataframe(product_summary, hide_index=True)
    st.subheader("Facturas, notas de crédito y OC")
    st.dataframe(detail.groupby(["Fecha", "Tipo", "Documento", "OC", "Archivo"], as_index=False).agg(
        Unidades=("Unidades", "sum"), Neto_sin_IVA=("Neto USD", "sum"),
    ), hide_index=True)
    st.download_button("Descargar detalle mensual CSV", detail.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"resumen-cliente-{month}.csv", key=f"client_month_download_{scope}")
    current_month = pd.Timestamp.now(tz="America/Guayaquil").strftime("%Y-%m")
    if not closed and month < current_month:
        st.caption("Confirma el cierre cuando hayas cargado todas las facturas y notas de crédito de este cliente para el mes.")
        complete = st.checkbox("Confirmo que el mes está completo", key=f"client_month_complete_{scope}_{client_id}_{month}")
        if st.button("Guardar cierre mensual", disabled=not complete, key=f"client_month_save_{scope}"):
            save_central_invoice_store(documents, {**closures, snapshot_key: rows})


def central_invoice_upload():
    st.title("Carga general de facturas PDF · ZICO")
    st.caption("Carga un PDF acumulado o varios PDF. El reparto alimenta Control Comercial, Fill Rate y los tableros KAM de ZICO.")
    saved = st.session_state.get("central_invoice_documents", [])
    st.caption(f"{len(saved)} documentos guardados en el registro compartido de este navegador.")
    if saved:
        with st.expander("Historial de facturas compartidas"):
            st.dataframe(pd.DataFrame([{"Cliente": doc["customer"], "Factura o NC": doc["invoice"], "Archivo": doc["archivo"], "Corte": max(line["date"] for line in doc["lines"])} for doc in saved]), hide_index=True)
    files = st.file_uploader("Facturas de Odoo (.pdf)", type="pdf", accept_multiple_files=True, key="central_pdf_files")
    if not files:
        return
    signature = tuple(file_signature(file) for file in files)
    revision = st.session_state.get("central_pdf_saved_revision", "")
    cache_key = (signature, revision)
    if st.session_state.get("central_preview_key") != cache_key:
        with st.spinner("Leyendo y conciliando los PDF…"):
            st.session_state.central_preview = central_pdf_preview(files, saved)
            st.session_state.central_preview_key = cache_key
    preview, accepted = st.session_state.central_preview
    table = pd.DataFrame(preview)
    if not table.empty:
        st.write(table.Resultado.value_counts().to_dict())
        if accepted:
            grouped = table.loc[table.Resultado.eq("Nueva")].groupby(["Tablero", "Cliente"], as_index=False).agg(
                Documentos=("Documento", "count"), Neto_sin_IVA=("Neto sin IVA", "sum"),
            )
            st.dataframe(grouped, hide_index=True)
        st.dataframe(table, hide_index=True)
    if st.button("Confirmar y distribuir facturas", type="primary", disabled=not accepted):
        save_central_invoice_store(saved + accepted, st.session_state.get("central_client_closures", {}))


selected_dashboard = st.sidebar.radio("Tablero", ["Control comercial", "Simulador de promociones", "Carga general de facturas PDF", "Resumen mensual por cliente", "ZICO · El Rosado", "ZICO · Corporación Favorita", "KAM DIGITAL – TÍA", "KAM Digital · Santa María"])
central_command = st.session_state.get("central_pdf_command", {"action": "load", "revision": "initial", "payload": ""})
central_result = browser_store(**central_command, storage_key="zico-facturas-pdf-compartidas-v1", key="central_pdf_store")
if isinstance(central_result, dict):
    if central_result.get("action") == "loaded" and not st.session_state.get("central_pdf_loaded"):
        st.session_state.central_pdf_loaded = True
        try:
            if central_result.get("payload"):
                stored = json.loads(zlib.decompress(base64.b64decode(central_result["payload"])))
                st.session_state.central_invoice_documents = stored if isinstance(stored, list) else stored["documents"]
                st.session_state.central_client_closures = {} if isinstance(stored, list) else stored.get("closures", {})
        except (ValueError, zlib.error):
            st.error("No se pudo recuperar el registro compartido del navegador.")
        st.rerun()
    elif central_result.get("action") == "error":
        st.warning("El navegador no pudo guardar o recuperar el registro compartido.")
if selected_dashboard == "Carga general de facturas PDF":
    central_invoice_upload()
    st.stop()
if selected_dashboard == "Resumen mensual por cliente":
    st.title("Resumen mensual por cliente · ZICO")
    client_monthly_summary()
    st.stop()
if selected_dashboard == "ZICO · El Rosado":
    rosado_view()
    st.stop()
if selected_dashboard in {"ZICO · Corporación Favorita", "KAM DIGITAL – TÍA", "KAM Digital · Santa María"}:
    kam_view({"ZICO · Corporación Favorita": "Favorita", "KAM DIGITAL – TÍA": "TÍA", "KAM Digital · Santa María": "Santa María"}[selected_dashboard])
    st.stop()


commercial_company = st.sidebar.radio(
    "Empresa",
    ["ZICO", "DISLUB"],
    horizontal=True,
    key="commercial_company",
)
company_slug = commercial_company.lower()
commercial_storage_key = (
    "control-comercial-corte-v1"
    if commercial_company == "ZICO"
    else "control-comercial-corte-dislub-v1"
)
profit_storage_key = (
    "control-comercial-rentabilidad-v1"
    if commercial_company == "ZICO"
    else "control-comercial-rentabilidad-dislub-v1"
)
close_storage_key = (
    "control-comercial-cierres-v1"
    if commercial_company == "ZICO"
    else "control-comercial-cierres-dislub-v1"
)
company_monthly_budgets = DEFAULT_MONTHLY_BUDGETS if commercial_company == "ZICO" else {}

if "loaded_commercial_company" not in st.session_state:
    st.session_state.loaded_commercial_company = commercial_company
elif st.session_state.loaded_commercial_company != commercial_company:
    st.session_state.loaded_commercial_company = commercial_company
    st.session_state.active_bundle = blank_bundle()
    st.session_state.current_weekly_order = pd.DataFrame(columns=["code", "ordered"])
    st.session_state.profit_store = blank_profit_store()
    st.session_state.close_store = blank_close_store()
    st.session_state.storage_command = {"action": "load", "revision": f"load-{company_slug}-{uuid.uuid4().hex}", "payload": ""}
    st.session_state.profit_storage_command = {"action": "load", "revision": f"load-profit-{company_slug}-{uuid.uuid4().hex}", "payload": ""}
    st.session_state.close_storage_command = {"action": "load", "revision": f"load-close-{company_slug}-{uuid.uuid4().hex}", "payload": ""}
    for key in [
        "storage_loaded", "profit_storage_loaded", "close_storage_loaded",
        "validated_bundle", "validation_summary", "validated_signature",
        "profit_candidate", "profit_validation", "profit_validated_signature",
        "current_weekly_order_signature", "selected_close_month",
        "reset_pending", "reset_all_pending",
    ]:
        st.session_state.pop(key, None)
    st.session_state.upload_generation = st.session_state.get("upload_generation", 0) + 1
    st.session_state.weekly_order_generation = st.session_state.get("weekly_order_generation", 0) + 1
    st.rerun()


if st.session_state.get("app_data_version") != APP_DATA_VERSION:
    st.session_state.active_bundle = blank_bundle()
    st.session_state.app_data_version = APP_DATA_VERSION
    for stale_key in ["validated_bundle", "validation_summary", "validated_signature", "reset_pending"]:
        st.session_state.pop(stale_key, None)
if "upload_generation" not in st.session_state:
    st.session_state.upload_generation = 0
if "weekly_order_generation" not in st.session_state:
    st.session_state.weekly_order_generation = 0
if "current_weekly_order" not in st.session_state:
    st.session_state.current_weekly_order = st.session_state.active_bundle.get("weekly_order", pd.DataFrame(columns=["code", "ordered"])).copy()
if "storage_command" not in st.session_state:
    st.session_state.storage_command = {"action": "load", "revision": "initial", "payload": ""}
command = st.session_state.storage_command
storage_result = browser_store(**command, storage_key=commercial_storage_key, key=f"saved_commercial_cut_{company_slug}")
if isinstance(storage_result, dict):
    if storage_result.get("action") == "loaded" and not st.session_state.get("storage_loaded"):
        st.session_state.storage_loaded = True
        if storage_result.get("payload"):
            try:
                st.session_state.active_bundle = unpack_bundle(storage_result["payload"])
                st.session_state.current_weekly_order = st.session_state.active_bundle.get("weekly_order", pd.DataFrame(columns=["code", "ordered"])).copy()
                st.session_state.storage_notice = "Se recuperó el último corte guardado en este navegador."
            except Exception as exc:
                st.session_state.storage_notice = f"No pude recuperar la copia del navegador: {exc}"
        elif not st.session_state.active_bundle["forecast"].empty:
            st.session_state.storage_command = {"action": "save", "revision": uuid.uuid4().hex, "payload": pack_bundle(st.session_state.active_bundle)}
        st.rerun()
    elif storage_result.get("action") in ["saved", "cleared"] and storage_result.get("revision") == command["revision"]:
        st.session_state.storage_command = {"action": "load", "revision": command["revision"], "payload": ""}
        st.session_state.storage_notice = "Corte guardado en este navegador." if storage_result["action"] == "saved" else "Copia guardada eliminada."
    elif storage_result.get("action") == "error":
        st.session_state.storage_notice = f"No se pudo guardar en este navegador: {storage_result.get('message', 'error desconocido')}"

# Rentabilidad uses a separate browser record and never reads or mutates the
# forecast/stock/fill-rate bundle above.
if "profit_store" not in st.session_state:
    st.session_state.profit_store = blank_profit_store()
if "profit_storage_command" not in st.session_state:
    st.session_state.profit_storage_command = {"action": "load", "revision": "initial-profit", "payload": ""}
profit_command = st.session_state.profit_storage_command
profit_storage_result = browser_store(
    **profit_command,
    storage_key=profit_storage_key,
    fallback_key="control-comercial-corte-v1" if commercial_company == "ZICO" else "",
    key=f"saved_profitability_cuts_{company_slug}",
)
if isinstance(profit_storage_result, dict):
    if profit_storage_result.get("action") == "loaded" and not st.session_state.get("profit_storage_loaded"):
        st.session_state.profit_storage_loaded = True
        if profit_storage_result.get("payload"):
            try:
                st.session_state.profit_store = unpack_profit_store(profit_storage_result["payload"])
                if profit_storage_result.get("source") == "fallback":
                    st.session_state.profit_storage_command = {
                        "action": "save",
                        "revision": uuid.uuid4().hex,
                        "payload": pack_profit_store(st.session_state.profit_store),
                    }
                    st.session_state.profit_notice = "Se recuperó Rentabilidad del almacenamiento anterior y se separó del corte comercial."
                else:
                    st.session_state.profit_notice = "Se recuperó el histórico de Rentabilidad guardado en este navegador."
            except Exception as exc:
                st.session_state.profit_notice = f"No pude recuperar Rentabilidad: {exc}"
        st.rerun()
    elif profit_storage_result.get("action") in ["saved", "cleared"] and profit_storage_result.get("revision") == profit_command["revision"]:
        st.session_state.profit_storage_command = {"action": "load", "revision": profit_command["revision"], "payload": ""}
        st.session_state.profit_notice = "Rentabilidad guardada en este navegador." if profit_storage_result["action"] == "saved" else "Rentabilidad eliminada."
    elif profit_storage_result.get("action") == "error":
        st.session_state.profit_notice = f"No se pudo guardar Rentabilidad: {profit_storage_result.get('message', 'error desconocido')}"

if selected_dashboard == "Simulador de promociones":
    from promotion_simulator import render_promotion_simulator
    render_promotion_simulator(st.session_state.profit_store, commercial_company, profitability_lines)
    st.stop()

# Month-end snapshots are intentionally stored separately. Once saved, a
# historical month does not change when a new operational cut is uploaded.
if "close_store" not in st.session_state:
    st.session_state.close_store = blank_close_store()
if "close_storage_command" not in st.session_state:
    st.session_state.close_storage_command = {"action": "load", "revision": "initial-close", "payload": ""}
close_command = st.session_state.close_storage_command
close_storage_result = browser_store(
    **close_command,
    storage_key=close_storage_key,
    key=f"saved_month_closures_{company_slug}",
)
if isinstance(close_storage_result, dict):
    if close_storage_result.get("action") == "loaded" and not st.session_state.get("close_storage_loaded"):
        st.session_state.close_storage_loaded = True
        if close_storage_result.get("payload"):
            try:
                st.session_state.close_store = unpack_close_store(close_storage_result["payload"])
                st.session_state.close_notice = "Se recuperaron los cierres mensuales guardados."
            except Exception as exc:
                st.session_state.close_notice = f"No pude recuperar los cierres: {exc}"
        st.rerun()
    elif close_storage_result.get("action") in ["saved", "cleared"] and close_storage_result.get("revision") == close_command["revision"]:
        st.session_state.close_storage_command = {"action": "load", "revision": close_command["revision"], "payload": ""}
        st.session_state.close_notice = "Cierre mensual guardado en este navegador." if close_storage_result["action"] == "saved" else "Cierres mensuales eliminados."
    elif close_storage_result.get("action") == "error":
        st.session_state.close_notice = f"No se pudo guardar el cierre: {close_storage_result.get('message', 'error desconocido')}"

# Automatically preserve completed historical months found in Rentabilidad.
# The active month remains a live draft until the user explicitly closes it.
if st.session_state.get("profit_storage_loaded") and st.session_state.get("close_storage_loaded"):
    active_cutoff = st.session_state.active_bundle.get("cutoff", pd.NaT)
    active_period = (
        pd.Timestamp(active_cutoff).to_period("M")
        if not pd.isna(active_cutoff)
        else pd.Timestamp.today().to_period("M")
    )
    auto_registered = []
    auto_updated = []
    for history_key, history_cut in st.session_state.profit_store.get("months", {}).items():
        if "::" in history_key:
            continue
        try:
            history_period = pd.Period(history_key, freq="M")
        except (TypeError, ValueError):
            continue
        existing_history = st.session_state.close_store.get("months", {}).get(history_key)
        needs_product_detail = bool(existing_history) and not existing_history.get("products")
        if (
            history_period > active_period
            or (history_period == active_period and not needs_product_detail)
            or (existing_history and not needs_product_detail)
        ):
            continue
        history_invoices = history_cut.get("invoices", pd.DataFrame())
        history_costs = history_cut.get("costs", pd.DataFrame())
        history_snapshot = build_close_snapshot(
            history_key,
            (existing_history or {}).get("budget", company_monthly_budgets.get(history_key, 0)),
            history_invoices,
            history_costs,
        )
        if history_snapshot:
            if existing_history:
                history_snapshot["saved_at"] = existing_history.get("saved_at", history_snapshot["saved_at"])
            st.session_state.close_store.setdefault("months", {})[history_key] = history_snapshot
            (auto_updated if existing_history else auto_registered).append(history_key)
    if auto_registered or auto_updated:
        st.session_state.close_storage_command = {
            "action": "save",
            "revision": uuid.uuid4().hex,
            "payload": pack_close_store(st.session_state.close_store),
        }
        messages = []
        if auto_registered:
            messages.append(f"cierres registrados: {', '.join(auto_registered)}")
        if auto_updated:
            messages.append(f"detalle por producto agregado: {', '.join(auto_updated)}")
        st.session_state.close_notice = "Se actualizó el histórico automáticamente: " + "; ".join(messages) + "."
        st.rerun()

with st.sidebar:
    st.header(f"Actualizar información · {commercial_company}")
    st.caption(f"Este espacio pertenece únicamente a {commercial_company}. Sus datos no se mezclan con la otra empresa. El corte validado se guarda en este navegador y vuelve al refrescar.")
    if st.session_state.get("storage_notice"):
        st.info(st.session_state.pop("storage_notice"))
    has_current_data = not st.session_state.active_bundle["forecast"].empty
    if has_current_data:
        st.caption("Puede subir solo las facturas nuevas. El forecast y el stock actuales se conservan si no carga otros archivos.")
    else:
        st.info("Nuevo mes: cargue forecast, stock y facturas para comenzar.")

    if st.button("🗓️ Iniciar nuevo mes", use_container_width=True):
        st.session_state.reset_pending = True
    if st.session_state.get("reset_pending"):
        st.warning("Esto quitará de la pantalla todos los datos actuales.")
        confirm_col, cancel_col = st.columns(2)
        if confirm_col.button("Sí, dejar en blanco", type="primary", use_container_width=True):
            st.session_state.active_bundle = blank_bundle()
            st.session_state.current_weekly_order = pd.DataFrame(columns=["code", "ordered"])
            st.session_state.pop("current_weekly_order_signature", None)
            st.session_state.weekly_order_generation += 1
            st.session_state.storage_loaded = True
            st.session_state.storage_command = {"action": "clear", "revision": uuid.uuid4().hex, "payload": ""}
            st.session_state.upload_generation += 1
            for key in ["validated_bundle", "validation_summary", "validated_signature", "reset_pending"]:
                st.session_state.pop(key, None)
            st.rerun()
        if cancel_col.button("Cancelar", use_container_width=True):
            st.session_state.pop("reset_pending", None)
            st.rerun()

    st.divider()
    if st.button("🗑️ Borrar toda la información", use_container_width=True):
        st.session_state.reset_all_pending = True
    if st.session_state.get("reset_all_pending"):
        st.error(
            f"Se eliminarán únicamente los datos de {commercial_company}: corte comercial, Forecast, stock, facturas, Rentabilidad y cierres guardados. "
            "La información de la otra empresa no se modificará. "
            "Los archivos originales de su computadora no se borrarán."
        )
        delete_col, keep_col = st.columns(2)
        if delete_col.button("Sí, borrar todo", type="primary", use_container_width=True):
            st.session_state.active_bundle = blank_bundle()
            st.session_state.profit_store = blank_profit_store()
            st.session_state.close_store = blank_close_store()
            st.session_state.current_weekly_order = pd.DataFrame(columns=["code", "ordered"])
            st.session_state.weekly_order_generation += 1
            st.session_state.storage_loaded = True
            st.session_state.profit_storage_loaded = True
            st.session_state.close_storage_loaded = True
            st.session_state.storage_command = {"action": "clear", "revision": uuid.uuid4().hex, "payload": ""}
            st.session_state.profit_storage_command = {"action": "clear", "revision": uuid.uuid4().hex, "payload": ""}
            st.session_state.close_storage_command = {"action": "clear", "revision": uuid.uuid4().hex, "payload": ""}
            st.session_state.upload_generation += 1
            for key in [
                "validated_bundle", "validation_summary", "validated_signature", "reset_pending", "reset_all_pending",
                "profit_candidate", "profit_validation", "profit_validated_signature", "profit_risk_view",
                "current_weekly_order_signature", "selected_close_month",
            ]:
                st.session_state.pop(key, None)
            st.session_state.storage_notice = f"Toda la información de {commercial_company} fue eliminada. La otra empresa se conserva."
            st.rerun()
        if keep_col.button("Cancelar borrado", use_container_width=True):
            st.session_state.pop("reset_all_pending", None)
            st.rerun()

    generation = st.session_state.upload_generation
    forecast_file = st.file_uploader("Forecast (.xlsx)", type="xlsx", key=f"forecast_{generation}")
    daily_candidate, daily_error = None, None
    daily_month, first_year = None, None
    sku_overrides = {}
    if forecast_file and commercial_company == "DISLUB" and st.checkbox(
        "Forecast diario", value=True, key=f"daily_forecast_{generation}"
    ):
        first_year = st.number_input(
            "Año de la primera fecha del archivo", min_value=2000, max_value=2100,
            value=2026, step=1, key=f"forecast_year_{generation}",
        )
        try:
            raw_daily, daily_dates = read_daily_forecast(forecast_file, int(first_year))
            daily_month = st.selectbox(
                "Mes del forecast",
                list(dict.fromkeys(str(date.to_period("M")) for date in daily_dates)),
                key=f"forecast_month_{generation}",
            )
            preview = aggregate_daily_forecast(raw_daily, daily_dates, daily_month, {})
            for row, product in preview.loc[preview["code"].isna(), "product"].items():
                sku_overrides[row] = st.text_input(
                    f"SKU de {product}", key=f"daily_sku_{daily_month}_{generation}_{row}",
                ).strip()
            if any(not re.fullmatch(r"\d{7,8}", code) for code in sku_overrides.values()):
                raise ValueError("Complete los SKU pendientes con el código de Odoo.")
            daily_candidate = aggregate_daily_forecast(raw_daily, daily_dates, daily_month, sku_overrides)
            start, end = map(pd.Timestamp, daily_candidate[["forecast_start", "forecast_end"]].iloc[0])
            coverage = "mes completo" if start.day == 1 and end.day == end.days_in_month else "periodo parcial"
            st.caption(f"{start:%d/%m/%Y} al {end:%d/%m/%Y} · {coverage} · {daily_candidate['forecast'].sum():,.0f} unidades")
        except (ValueError, IndexError) as exc:
            daily_error = str(exc)
            st.warning(daily_error)
    forecast_preview = None
    forecast_choices = {}
    forecast_file_id = file_signature(forecast_file)
    if forecast_file and daily_candidate is None and not daily_error:
        try:
            forecast_preview = read_forecast(forecast_file)
            repeated_skus = forecast_preview.loc[forecast_preview.code.duplicated(keep=False)]
            for sku, rows in repeated_skus.groupby("code"):
                units = sorted(set(rows.forecast))
                options = ["Pendiente", *[f"Usar {value:,.0f} unidades" for value in units], f"Sumar las filas: {sum(rows.forecast):,.0f} unidades"]
                choice = st.selectbox(f"Forecast duplicado · SKU {sku}", options, key=f"forecast_duplicate_{generation}_{forecast_file_id[2]}_{sku}")
                if choice != "Pendiente":
                    index = options.index(choice)
                    forecast_choices[sku] = units[index - 1] if index <= len(units) else sum(rows.forecast)
            if not repeated_skus.empty:
                st.caption("Elige la cantidad aprobada. Suma las filas únicamente si son volúmenes adicionales.")
        except (ValueError, TypeError, OSError) as exc:
            daily_error = str(exc)
            st.warning(daily_error)
    stock_file = st.file_uploader("Stock (.xlsx)", type="xlsx", key=f"stock_{generation}")
    pdf_files = st.file_uploader(
        "Facturas nuevas (.pdf)", type="pdf", accept_multiple_files=True, key=f"pdf_{generation}"
    )
    st.caption("Puede seleccionar varios PDF a la vez. Las facturas cuyo número ya esté guardado se ignorarán.")
    signature = (
        forecast_file_id,
        file_signature(stock_file),
        tuple(file_signature(file) for file in pdf_files or []),
        first_year, daily_month, tuple(sku_overrides.items()), tuple(forecast_choices.items()),
        st.session_state.get("central_pdf_saved_revision", ""),
    )
    if st.session_state.get("validated_signature") != signature:
        st.session_state.pop("validated_bundle", None)
        st.session_state.pop("validation_summary", None)

    if st.button("Prevalidar información", type="primary", use_container_width=True):
        try:
            active = st.session_state.active_bundle
            if daily_error:
                raise ValueError(daily_error)
            if daily_candidate is not None:
                candidate_forecast = daily_candidate
            else:
                candidate_forecast = forecast_preview.copy() if forecast_preview is not None else active["forecast"].copy()
                for sku, units in forecast_choices.items():
                    match = candidate_forecast.code.eq(sku)
                    keep = candidate_forecast.loc[match].iloc[[0]].copy()
                    keep["forecast"] = units
                    candidate_forecast = pd.concat([candidate_forecast.loc[~match], keep], ignore_index=True)
            if stock_file:
                candidate_stock, candidate_lots = read_stock(stock_file)
            else:
                candidate_stock, candidate_lots = active["stock"].copy(), active["lots"].copy()

            parsed_invoices = read_invoice_pdfs(pdf_files)
            if parsed_invoices.empty:
                parsed_invoices = pd.DataFrame(columns=active["invoices"].columns)
            combined_invoices, new_invoices, repeated_invoice_ids, duplicate_upload_lines = merge_new_invoices(
                active["invoices"], parsed_invoices
            )
            if not pdf_files:
                combined_invoices = central_operational_invoices(combined_invoices, commercial_company)
            cutoff_candidate = pd.to_datetime(combined_invoices["date"]).max() if not combined_invoices.empty else pd.NaT
            errors, warnings = validate_bundle(candidate_forecast, candidate_stock, combined_invoices, new_invoices)

            st.session_state.validated_signature = signature
            st.session_state.validation_summary = {
                "errors": errors,
                "warnings": warnings,
                "read_lines": len(parsed_invoices),
                "read_invoices": int(parsed_invoices["invoice"].nunique()) if not parsed_invoices.empty else 0,
                "new_lines": len(new_invoices),
                "new_invoices": int(new_invoices["invoice"].nunique()) if not new_invoices.empty else 0,
                "duplicate_invoices": len(repeated_invoice_ids),
                "duplicates": duplicate_upload_lines,
                "date_min": new_invoices["date"].min() if not new_invoices.empty else None,
                "date_max": new_invoices["date"].max() if not new_invoices.empty else None,
                "cutoff": cutoff_candidate,
            }
            if not errors:
                st.session_state.validated_bundle = {"forecast": candidate_forecast, "stock": candidate_stock, "lots": candidate_lots, "invoices": combined_invoices, "fill_rate_invoices": active.get("fill_rate_invoices", blank_bundle()["fill_rate_invoices"]).copy(), "orders": active.get("orders", blank_bundle()["orders"]).copy(), "weekly_order": active.get("weekly_order", pd.DataFrame(columns=["code", "ordered"])).copy(), "cutoff": cutoff_candidate}
        except Exception as exc:
            st.session_state.validated_signature = signature
            st.session_state.validation_summary = {"errors": [f"No pude leer los archivos: {exc}"], "warnings": [], "read_lines": 0, "read_invoices": 0, "new_lines": 0, "new_invoices": 0, "duplicate_invoices": 0, "duplicates": 0, "date_min": None, "date_max": None, "cutoff": None}
            st.session_state.pop("validated_bundle", None)

    summary = st.session_state.get("validation_summary")
    if summary:
        if summary["errors"]:
            st.error("Prevalidación no aprobada")
            for message in summary["errors"]:
                st.write(f"• {message}")
        else:
            st.success("Información conforme")
            if summary["new_lines"]:
                st.write(f"Se agregarán **{summary['new_invoices']} facturas nuevas** con **{summary['new_lines']} líneas**.")
                st.write(f"Fechas: **{pd.Timestamp(summary['date_min']).strftime('%d-%b-%Y')}** a **{pd.Timestamp(summary['date_max']).strftime('%d-%b-%Y')}**.")
            else:
                st.write("No se cargaron facturas nuevas.")
            if summary.get("duplicate_invoices"):
                st.info(f"Se ignoraron **{summary['duplicate_invoices']} facturas ya guardadas** porque su número de factura ya existe.")
            if summary.get("cutoff") is not None and not pd.isna(summary["cutoff"]):
                st.write(f"**Fecha de corte que usará el dashboard: {pd.Timestamp(summary['cutoff']).strftime('%d/%m/%Y')}**")
            if summary["duplicates"]:
                st.info(f"También se ignoraron {summary['duplicates']} líneas idénticas repetidas dentro del archivo.")
            for message in summary["warnings"]:
                st.warning(message)

    can_update = "validated_bundle" in st.session_state and not (summary or {}).get("errors")
    if st.button("Cargar y actualizar dashboard", disabled=not can_update, use_container_width=True):
        for field in ("fill_rate_invoices", "orders", "fill_rate_use_commercial_invoices", "fill_rate_excluded_orders"):
            if field in st.session_state.active_bundle:
                st.session_state.validated_bundle[field] = st.session_state.active_bundle[field]
        st.session_state.active_bundle = st.session_state.validated_bundle
        st.session_state.storage_loaded = True
        st.session_state.storage_command = {"action": "save", "revision": uuid.uuid4().hex, "payload": pack_bundle(st.session_state.active_bundle)}
        st.session_state.pop("validated_bundle", None)
        st.session_state.pop("validation_summary", None)
        st.success("Dashboard actualizado.")
        st.rerun()

active = st.session_state.active_bundle
forecast_df = active["forecast"]
stock_df = active["stock"]
lots_df = active["lots"]
period = pd.Timestamp(active["cutoff"]).to_period("M") if pd.notna(active["cutoff"]) else None
invoice_df = central_operational_invoices(active["invoices"], commercial_company, period)
local_fill_rate_invoices = active.get("fill_rate_invoices", blank_bundle()["fill_rate_invoices"])
fill_rate_invoice_df = central_operational_invoices(local_fill_rate_invoices, commercial_company)
orders_df = active.get("orders", blank_bundle()["orders"])

if forecast_df.empty or stock_df.empty or invoice_df.empty:
    st.markdown(f'<div class="hero"><h1>Control comercial · {commercial_company}</h1><p>Comience un nuevo mes cargando la información exclusiva de {commercial_company}.</p></div>', unsafe_allow_html=True)
    st.title("La aplicación está en blanco")
    st.write("Para crear el análisis del mes, cargue en el panel izquierdo:")
    st.write("1. **Forecast del mes** en Excel")
    st.write("2. **Stock disponible** en Excel")
    st.write("3. **Facturas del mes** en PDF")
    st.info("Después pulse **Prevalidar información**. Si los datos están conformes, se habilitará **Cargar y actualizar dashboard**.")
    st.stop()

cutoff = pd.Timestamp(invoice_df["date"].max())
forecast_period = None
if commercial_company == "DISLUB" and {"forecast_start", "forecast_end"}.issubset(forecast_df):
    start, end = map(pd.Timestamp, forecast_df[["forecast_start", "forecast_end"]].iloc[0])
    forecast_period = (start, end)
    invoice_dates = pd.to_datetime(invoice_df["date"]).dt.normalize()
    invoice_df = invoice_df.loc[invoice_dates.between(start, end)].copy()
month_names = {1:"enero", 2:"febrero", 3:"marzo", 4:"abril", 5:"mayo", 6:"junio", 7:"julio", 8:"agosto", 9:"septiembre", 10:"octubre", 11:"noviembre", 12:"diciembre"}
source_label = f"Corte actual: {cutoff.day} de {month_names[cutoff.month]} de {cutoff.year}"

analysis, elapsed = build_analysis(forecast_df, stock_df, invoice_df, cutoff, forecast_period)
sold_forecast = analysis.loc[analysis["forecast"].notna(), "sold"].sum()
forecast_total = analysis["forecast"].fillna(0).sum()

st.markdown(f'<div class="hero"><h1>Control comercial · {commercial_company}</h1><p>{source_label}. Vea qué pasa y qué hacer.</p></div>', unsafe_allow_html=True)
if forecast_period:
    coverage = "mes completo" if start.day == 1 and end.day == end.days_in_month else "periodo parcial"
    st.caption(f"Forecast del {start:%d/%m/%Y} al {end:%d/%m/%Y} · {coverage}. Solo se cuentan facturas de esas fechas.")

# KPIs ejecutivos del resumen: venta, forecast asegurado y riesgo de inventario.
summary_analysis = analysis.copy()
summary_weekly_order = st.session_state.get(
    "current_weekly_order",
    pd.DataFrame(columns=["code", "ordered"]),
)
if not summary_weekly_order.empty:
    summary_analysis = summary_analysis.merge(
        summary_weekly_order.rename(columns={"ordered": "upcoming_order"}),
        on="code",
        how="left",
    )
else:
    summary_analysis["upcoming_order"] = 0

summary_analysis["upcoming_order"] = pd.to_numeric(
    summary_analysis["upcoming_order"], errors="coerce"
).fillna(0)
summary_analysis["available"] = pd.to_numeric(
    summary_analysis["available"], errors="coerce"
).fillna(0)
summary_analysis["sold"] = pd.to_numeric(
    summary_analysis["sold"], errors="coerce"
).fillna(0)
summary_analysis["forecast"] = pd.to_numeric(
    summary_analysis["forecast"], errors="coerce"
)

forecast_rows = summary_analysis[summary_analysis["forecast"].notna()].copy()
forecast_rows["secured_units"] = (
    forecast_rows["sold"] + forecast_rows["upcoming_order"]
).clip(lower=0)
forecast_rows["secured_units"] = forecast_rows[
    ["secured_units", "forecast"]
].min(axis=1)
forecast_secured_rate = (
    forecast_rows["secured_units"].sum() / forecast_total
    if forecast_total else 0
)

summary_analysis["confirmed_uncovered"] = (
    summary_analysis["upcoming_order"] - summary_analysis["available"]
).clip(lower=0)
summary_analysis["summary_critical"] = (
    summary_analysis["confirmed_uncovered"].gt(0)
    | (
        summary_analysis["available"].le(0)
        & summary_analysis["remaining"].gt(0)
    )
)
summary_critical_skus = int(summary_analysis["summary_critical"].sum())
summary_missing_units = float(summary_analysis["missing_stock"].sum())

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Forecast del periodo" if forecast_period else "Forecast del mes", f"{forecast_total:,.0f} un.")
c2.metric(
    "Facturado contra forecast",
    f"{sold_forecast:,.0f} un.",
    help="No incluye facturas de exportación 001-901.",
)
c3.metric(
    "Avance",
    f"{sold_forecast / forecast_total:.1%}" if forecast_total else "0,0%",
    f"{sold_forecast / forecast_total - elapsed:+.1%} vs. tiempo" if forecast_total else None,
)
c4.metric(
    "Forecast asegurado",
    f"{forecast_secured_rate:.1%}",
    help="Porcentaje del forecast ya cubierto por facturación + pedidos confirmados, limitado al forecast de cada SKU.",
)
c5.metric(
    "🔴 SKU críticos",
    f"{summary_critical_skus:,}",
    help="SKU con pedido confirmado sin cobertura suficiente o sin stock mientras aún falta forecast por vender.",
)
c6.metric(
    "⚠️ Faltante de stock",
    f"{summary_missing_units:,.0f} un.",
    help="Unidades adicionales requeridas para tener capacidad de cumplir el forecast pendiente.",
)
if not forecast_total:
    st.info("El forecast seleccionado suma cero unidades.")
elif forecast_period:
    st.info(f"Se facturó el {sold_forecast / forecast_total:.1%} del forecast y ha transcurrido el {elapsed:.1%} del periodo al corte de facturación.")
elif sold_forecast / forecast_total > elapsed:
    st.success(f"En general vamos adelantados: se vendió {sold_forecast / forecast_total:.1%} del forecast y ha pasado {elapsed:.1%} del mes.")
else:
    st.warning(f"En general vamos atrasados: se vendió {sold_forecast / forecast_total:.1%} del forecast y ha pasado {elapsed:.1%} del mes.")

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10 = st.tabs([
    "Resumen", "Qué hacer", "Todos los productos", "Facturas", "Ventas por cliente",
    "Pedido semanal", "Fill Rate", "Rentabilidad", f"Cierre de mes {commercial_company}", "Comparador DISLUB",
])

with tab1:
    left, right = st.columns([1, 1])
    with left:
        progress = pd.DataFrame({
            "Indicador": ["Mes transcurrido", "Forecast facturado", "Forecast asegurado"],
            "Porcentaje": [
                elapsed,
                sold_forecast / forecast_total if forecast_total else 0,
                forecast_secured_rate,
            ],
        })
        fig = px.bar(
            progress,
            x="Indicador",
            y="Porcentaje",
            text_auto=".0%",
            color="Indicador",
            color_discrete_sequence=["#9fbad0", "#1f6d8c", "#43aa8b"],
        )
        fig.update_layout(
            title="¿Vamos al ritmo correcto y cuánto ya está asegurado?",
            showlegend=False,
            yaxis_tickformat=".0%",
            yaxis_range=[0, max(.5, progress["Porcentaje"].max() * 1.25)],
            height=360,
        )
        st.plotly_chart(fig, width="stretch")

    with right:
        counts = analysis["status"].value_counts().rename_axis("Estado").reset_index(name="Productos")
        fig = px.bar(
            counts,
            x="Productos",
            y="Estado",
            orientation="h",
            color="Estado",
            color_discrete_map=COLORS,
            text_auto=True,
        )
        fig.update_layout(
            title="Estado del portafolio",
            showlegend=False,
            height=360,
            yaxis={"categoryorder": "total ascending"},
        )
        st.plotly_chart(fig, width="stretch")

    st.subheader("Atención inmediata · Top 5")
    st.caption("Los productos que requieren acción primero por pedidos sin cobertura, falta de stock o riesgo de incumplir el forecast.")

    urgent = summary_analysis.copy()
    urgent["attention_rank"] = 3
    urgent.loc[urgent["missing_stock"].gt(0), "attention_rank"] = 2
    urgent.loc[
        urgent["available"].le(0) & urgent["remaining"].gt(0),
        "attention_rank",
    ] = 1
    urgent.loc[urgent["confirmed_uncovered"].gt(0), "attention_rank"] = 0
    urgent["attention_units"] = urgent[
        ["confirmed_uncovered", "missing_stock", "remaining"]
    ].max(axis=1)
    urgent = urgent[
        urgent["attention_rank"].lt(3)
    ].sort_values(
        ["attention_rank", "attention_units"],
        ascending=[True, False],
    ).head(5)

    if urgent.empty:
        st.success("No hay alertas críticas de abastecimiento en este corte.")
    else:
        for _, row in urgent.iterrows():
            if row["confirmed_uncovered"] > 0:
                headline = "🔴 Pedido sin cobertura"
                recommendation = (
                    f"Cubrir {row['confirmed_uncovered']:,.0f} unidades de pedidos confirmados."
                )
            elif row["available"] <= 0 and row["remaining"] > 0:
                headline = "🔴 Sin stock"
                recommendation = f"Reponer {row['remaining']:,.0f} unidades."
            else:
                headline = "🟠 Falta stock"
                recommendation = (
                    f"Reponer {row['missing_stock']:,.0f} unidades para poder cumplir el forecast."
                )

            with st.container(border=True):
                st.markdown(f"**{headline} · {row['code']}** — {row['product']}")
                st.caption(
                    f"Forecast {row.forecast:,.0f} · Facturado {row.sold:,.0f} · "
                    f"Pedido por venir {row.upcoming_order:,.0f} · Stock {row.available:,.0f}"
                )
                st.markdown(f"**{recommendation}**")

with tab2:
    st.subheader("Centro de alertas comerciales")
    st.caption("Prioriza abastecimiento, pedidos confirmados, ritmo de venta y stock para decidir qué atender primero esta semana.")

    alerts = analysis.copy()
    upcoming_order = st.session_state.get(
        "current_weekly_order",
        pd.DataFrame(columns=["code", "ordered"]),
    )

    if not upcoming_order.empty:
        alerts = alerts.merge(
            upcoming_order.rename(columns={"ordered": "upcoming_order"}),
            on="code",
            how="left",
        )
    else:
        alerts["upcoming_order"] = 0

    for column in ["upcoming_order", "available", "sold", "remaining", "missing_stock"]:
        alerts[column] = pd.to_numeric(alerts[column], errors="coerce").fillna(0)
    alerts["forecast"] = pd.to_numeric(alerts["forecast"], errors="coerce")

    alerts["forecast_after_upcoming"] = (
        alerts["forecast"].fillna(0)
        - alerts["sold"]
        - alerts["upcoming_order"]
    )
    alerts["forecast_unsecured"] = alerts["forecast_after_upcoming"].clip(lower=0)
    alerts["confirmed_uncovered"] = (
        alerts["upcoming_order"] - alerts["available"]
    ).clip(lower=0)

    alerts["is_slow"] = (
        alerts["forecast"].fillna(0).gt(0)
        & alerts["advance"].notna()
        & alerts["advance"].lt(elapsed - 0.10)
        & alerts["sold"].lt(alerts["forecast"].fillna(0))
    )

    def opportunity_type(row):
        """Clasifica oportunidades que el equipo comercial sí puede ejecutar."""
        if row["available"] <= 0:
            return "Bloqueado por stock"
        if row["is_slow"] and row["forecast_unsecured"] > 0:
            return "Impulsar ahora"
        if row["status"] == "Hay que venderlo":
            return "Mover inventario"
        if row["upcoming_order"] > 0 and row["forecast_unsecured"] > 0:
            return "Asegurar pedido"
        if row["status"] in ["Más rápido", "Meta cumplida"]:
            return "Repetir lo que funciona"
        if row["forecast_unsecured"] > 0:
            return "Cerrar brecha"
        return "Mantener"

    alerts["opportunity_type"] = alerts.apply(opportunity_type, axis=1)

    def commercial_priority(row):
        # El stock habilita una acción, pero no define por sí solo la prioridad.
        if row["available"] <= 0:
            return "BAJO"
        if row["is_slow"] and row["forecast_unsecured"] > 0:
            return "ALTO"
        if row["status"] == "Hay que venderlo":
            return "ALTO"
        if row["upcoming_order"] > 0 and row["forecast_unsecured"] > 0:
            return "MEDIO"
        if row["status"] in ["Más rápido", "Meta cumplida"]:
            return "MEDIO"
        return "BAJO"

    alerts["commercial_priority"] = alerts.apply(commercial_priority, axis=1)
    priority_order = {"CRÍTICO": 0, "ALTO": 1, "MEDIO": 2, "BAJO": 3}
    alerts["priority_rank"] = alerts["commercial_priority"].map(priority_order).fillna(99)
    alerts["sellable_opportunity"] = alerts[["forecast_unsecured", "available"]].min(axis=1).clip(lower=0)
    alerts["impact_units"] = alerts["sellable_opportunity"]

    def priority_action(row):
        if row["available"] <= 0:
            return "Sin inventario para vender hoy. Dejar fuera de la campaña comercial."
        if row["is_slow"] and row["forecast_unsecured"] > 0:
            return (
                f"Impulsar con clientes y canales activos: hay {row['sellable_opportunity']:,.0f} "
                "unidades disponibles para convertir en venta."
            )
        if row["status"] == "Hay que venderlo":
            return (
                f"Crear promoción o venta cruzada para mover {row['available']:,.0f} unidades disponibles."
            )
        if row["upcoming_order"] > 0 and row["forecast_unsecured"] > 0:
            return f"Confirmar el pedido de {row['upcoming_order']:,.0f} unidades y buscar venta adicional."
        if row["status"] == "Más rápido":
            return "Identificar cliente y canal ganador; repetir la acción comercial."
        if row["status"] == "Meta cumplida":
            return "Meta cumplida. Buscar recompra y venta cruzada sin descuento agresivo."
        if row["forecast_unsecured"] > 0:
            return f"Cerrar una brecha de {row['sellable_opportunity']:,.0f} unidades con clientes activos."
        return "Mantener seguimiento comercial."

    alerts["priority_action"] = alerts.apply(priority_action, axis=1)

    actionable = alerts[alerts["available"].gt(0)].copy()
    push_skus = int((actionable["commercial_priority"] == "ALTO").sum())
    opportunity_units = float(actionable["sellable_opportunity"].sum())
    slow_skus = int((actionable["is_slow"] & actionable["forecast_unsecured"].gt(0)).sum())
    order_skus = int((actionable["upcoming_order"].gt(0) & actionable["forecast_unsecured"].gt(0)).sum())
    success_skus = int(actionable["status"].isin(["Más rápido", "Meta cumplida"]).sum())

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("🎯 Para impulsar ahora", f"{push_skus:,} SKU")
    k2.metric("💰 Oportunidad vendible", f"{opportunity_units:,.0f} un.")
    k3.metric("📉 Venta por acelerar", f"{slow_skus:,} SKU")
    k4.metric("🤝 Pedidos por asegurar", f"{order_skus:,} SKU")
    k5.metric("⭐ Éxitos para repetir", f"{success_skus:,} SKU")

    st.divider()
    st.subheader("Oportunidades comerciales de esta semana")
    st.caption("Primero aparecen productos que sí tienen inventario y una oportunidad concreta de venta. El stock es solo una condición de apoyo.")

    top_alerts = alerts[
        alerts["commercial_priority"].isin(["ALTO", "MEDIO"])
        & alerts["available"].gt(0)
    ].copy()
    top_alerts = top_alerts.sort_values(
        ["priority_rank", "impact_units"],
        ascending=[True, False],
    ).head(10)

    priority_labels = {
        "CRÍTICO": "🔴 CRÍTICO",
        "ALTO": "🟠 ALTO",
        "MEDIO": "🟡 MEDIO",
        "BAJO": "🟢 BAJO",
    }

    if top_alerts.empty:
        st.success("No hay oportunidades comerciales prioritarias en este corte.")
    else:
        top_alerts["Prioridad"] = top_alerts["commercial_priority"].map(priority_labels)
        top_show = top_alerts[
            [
                "Prioridad", "code", "product", "opportunity_type", "advance",
                "forecast_unsecured", "sellable_opportunity", "available", "priority_action",
            ]
        ].rename(
            columns={
                "code": "Código",
                "product": "Producto",
                "opportunity_type": "Oportunidad",
                "advance": "Avance",
                "forecast_unsecured": "Meta pendiente",
                "sellable_opportunity": "Venta posible hoy",
                "available": "Inventario disponible",
                "priority_action": "Acción comercial",
            }
        )
        top_show["Avance"] = pd.to_numeric(top_show["Avance"], errors="coerce") * 100
        st.dataframe(
            top_show,
            width="stretch",
            hide_index=True,
            column_config={
                "Código": st.column_config.TextColumn(),
                "Producto": st.column_config.TextColumn(width="large"),
                "Avance": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
                "Meta pendiente": st.column_config.NumberColumn(format="%,.0f"),
                "Venta posible hoy": st.column_config.NumberColumn(format="%,.0f"),
                "Inventario disponible": st.column_config.NumberColumn(format="%,.0f"),
                "Acción comercial": st.column_config.TextColumn(width="large"),
            },
        )

    st.divider()
    st.subheader("Explorar oportunidades")

    f1, f2 = st.columns(2)
    with f1:
        selected_priorities = st.multiselect(
            "Prioridad comercial",
            ["ALTO", "MEDIO", "BAJO"],
            default=["ALTO", "MEDIO"],
            key="action_priority_filter",
        )
    with f2:
        selected_opportunities = st.multiselect(
            "Tipo de oportunidad",
            [
                "Impulsar ahora", "Mover inventario", "Asegurar pedido",
                "Repetir lo que funciona", "Cerrar brecha", "Mantener",
                "Bloqueado por stock",
            ],
            default=[
                "Impulsar ahora", "Mover inventario", "Asegurar pedido",
                "Repetir lo que funciona", "Cerrar brecha",
            ],
            key="action_status_filter",
        )

    search_action = st.text_input(
        "Buscar código o producto",
        key="action_search",
    )
    detail = alerts[
        alerts["commercial_priority"].isin(selected_priorities)
        & alerts["opportunity_type"].isin(selected_opportunities)
    ].copy()

    if search_action:
        detail = detail[
            detail["code"].str.contains(search_action, case=False, na=False)
            | detail["product"].str.contains(search_action, case=False, na=False)
        ]

    detail = detail.sort_values(
        ["priority_rank", "impact_units"],
        ascending=[True, False],
    )
    detail["Prioridad"] = detail["commercial_priority"].map(priority_labels)
    detail_show = detail[
        [
            "Prioridad", "opportunity_type", "code", "product", "advance",
            "forecast", "sold", "upcoming_order", "forecast_unsecured",
            "sellable_opportunity", "available", "priority_action",
        ]
    ].rename(
        columns={
            "opportunity_type": "Oportunidad",
            "code": "Código",
            "product": "Producto",
            "advance": "Avance",
            "forecast": "Forecast",
            "sold": "Facturado",
            "upcoming_order": "Pedido por venir",
            "forecast_unsecured": "Meta pendiente",
            "sellable_opportunity": "Venta posible hoy",
            "available": "Inventario disponible",
            "priority_action": "Acción comercial",
        }
    )
    detail_show["Avance"] = pd.to_numeric(detail_show["Avance"], errors="coerce") * 100

    st.dataframe(
        detail_show,
        width="stretch",
        hide_index=True,
        column_config={
            "Código": st.column_config.TextColumn(),
            "Producto": st.column_config.TextColumn(width="large"),
            "Avance": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
            "Forecast": st.column_config.NumberColumn(format="%,.0f"),
            "Facturado": st.column_config.NumberColumn(format="%,.0f"),
            "Pedido por venir": st.column_config.NumberColumn(format="%,.0f"),
            "Meta pendiente": st.column_config.NumberColumn(format="%,.0f"),
            "Venta posible hoy": st.column_config.NumberColumn(format="%,.0f"),
            "Inventario disponible": st.column_config.NumberColumn(format="%,.0f"),
            "Acción comercial": st.column_config.TextColumn(width="large"),
        },
    )

with tab3:
    search_col, sort_col = st.columns([3, 1])
    with search_col:
        search = st.text_input("Buscar código o producto")
    with sort_col:
        product_sort = st.selectbox(
            "Ordenar productos por",
            ["Orden actual", "Mayor avance", "Menor avance"],
            key="all_products_sort",
        )
    full = analysis.copy()
    upcoming_order = st.session_state.current_weekly_order
    if not upcoming_order.empty:
        full = full.merge(upcoming_order.rename(columns={"ordered": "upcoming_order"}), on="code", how="left")
    else:
        full["upcoming_order"] = 0
    full["upcoming_order"] = pd.to_numeric(full["upcoming_order"], errors="coerce").fillna(0)
    full["forecast_after_upcoming"] = full["forecast"].fillna(0) - full["sold"] - full["upcoming_order"]
    if search:
        full = full[full["code"].str.contains(search, case=False, na=False) | full["product"].str.contains(search, case=False, na=False)]
    if product_sort == "Mayor avance":
        full = full.sort_values(["advance", "product"], ascending=[False, True], na_position="last")
    elif product_sort == "Menor avance":
        full = full.sort_values(["advance", "product"], ascending=[True, True], na_position="last")
    # Mantener el avance como valor numérico permite mostrar una barra visual
    # y el porcentaje en la misma celda, igual que en Oportunidades comerciales.
    full["Avance"] = pd.to_numeric(full["advance"], errors="coerce") * 100
    show = full[["code", "product", "forecast", "sold", "upcoming_order", "forecast_after_upcoming", "Avance", "available", "status", "action"]].rename(columns={"code":"Código", "product":"Producto", "forecast":"Forecast", "sold":"Facturado", "upcoming_order":"Pedido por venir", "forecast_after_upcoming":"Saldo tras pedido", "available":"Stock", "status":"Estado", "action":"Qué hacer"})
    styled_show = show.style.apply(
        lambda column: ["background-color: #e8f3ff; color: #174f7a; font-weight: 700" if show["Pedido por venir"].iloc[position] > 0 else "" for position in range(len(column))],
        subset=["Pedido por venir", "Saldo tras pedido"],
    )
    st.caption("Pedido por venir = pedidos cargados y confirmados en la pestaña Pedido semanal. Saldo tras pedido = forecast − facturado − pedido.")
    st.dataframe(styled_show, width="stretch", hide_index=True, column_config={"Código": st.column_config.TextColumn(), "Producto": st.column_config.TextColumn(width="large"), "Avance": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100, width="medium"), "Forecast": st.column_config.NumberColumn(format="%,.0f"), "Facturado": st.column_config.NumberColumn(format="%,.0f"), "Pedido por venir": st.column_config.NumberColumn(format="%,.0f"), "Saldo tras pedido": st.column_config.NumberColumn(format="%,.0f"), "Stock": st.column_config.NumberColumn(format="%,.0f")})

with tab4:
    weekly = invoice_df.groupby("week", as_index=False).agg(Unidades=("quantity", "sum"), Venta_neta=("net_sales", "sum"))
    fig = px.bar(weekly, x="week", y="Unidades", text_auto=",.0f", color_discrete_sequence=["#1f6d8c"])
    fig.update_layout(title="Unidades facturadas por semana", xaxis_title="Semana", yaxis_title="Unidades", height=330)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(invoice_df.sort_values("date", ascending=False), width="stretch", hide_index=True)

with tab5:
    customer_sales = invoice_df.copy()
    customer_sales["customer"] = customer_sales["customer"].fillna("").str.strip().replace("", "Cliente sin identificar")
    invoice_totals = customer_sales.groupby(["customer", "invoice", "date"], as_index=False).agg(
        Unidades=("quantity", "sum"),
        Venta_neta=("net_sales", "sum"),
    )
    customers = invoice_totals.groupby("customer", as_index=False).agg(
        Facturas=("invoice", "nunique"),
        Unidades=("Unidades", "sum"),
        Venta_neta=("Venta_neta", "sum"),
        Ultima_compra=("date", "max"),
    )
    customers["Ticket_promedio"] = customers["Venta_neta"] / customers["Facturas"].replace(0, pd.NA)
    total_customer_sales = customers["Venta_neta"].sum()
    customers["Participacion"] = customers["Venta_neta"] / total_customer_sales if total_customer_sales else 0
    customers = customers.sort_values("Venta_neta", ascending=False).reset_index(drop=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Venta neta", f"${total_customer_sales:,.2f}")
    m2.metric("Clientes", f"{customers['customer'].nunique():,.0f}")
    m3.metric("Facturas", f"{invoice_totals['invoice'].nunique():,.0f}")
    average_ticket = total_customer_sales / max(invoice_totals["invoice"].nunique(), 1)
    m4.metric("Ticket promedio", f"${average_ticket:,.2f}")

    st.subheader("¿Quiénes nos están comprando más?")
    top_customers = customers.head(15).sort_values("Venta_neta")
    fig = px.bar(
        top_customers,
        x="Venta_neta",
        y="customer",
        orientation="h",
        text_auto="$.2s",
        color="Venta_neta",
        color_continuous_scale=["#9fbad0", "#1f6d8c"],
    )
    fig.update_layout(height=max(380, len(top_customers) * 34), xaxis_title="Venta neta en dólares", yaxis_title="Cliente", coloraxis_showscale=False)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Resumen por cliente")
    customer_table = customers.rename(columns={
        "customer": "Cliente",
        "Venta_neta": "Venta neta",
        "Ticket_promedio": "Ticket promedio",
        "Participacion": "% de la venta",
        "Ultima_compra": "Última compra",
    }).copy()
    customer_table["% de la venta"] = customer_table["% de la venta"].map(lambda value: f"{value:.1%}")
    st.dataframe(
        customer_table[["Cliente", "Venta neta", "% de la venta", "Facturas", "Ticket promedio", "Unidades", "Última compra"]],
        width="stretch",
        hide_index=True,
        column_config={
            "Venta neta": st.column_config.NumberColumn(format="$%,.2f"),
            "% de la venta": st.column_config.TextColumn(width="small", help="Porcentaje de la venta neta total del mes"),
            "Ticket promedio": st.column_config.NumberColumn(format="$%,.2f"),
            "Unidades": st.column_config.NumberColumn(format="%,.0f"),
            "Última compra": st.column_config.DateColumn(format="DD/MM/YYYY"),
        },
    )

    selected_customer = st.selectbox("Ver las facturas de un cliente", customers["customer"].tolist())
    selected_invoices = invoice_totals[invoice_totals["customer"] == selected_customer].sort_values("date", ascending=False)
    st.dataframe(
        selected_invoices.rename(columns={"invoice": "Factura", "date": "Fecha", "Venta_neta": "Venta neta"})[["Factura", "Fecha", "Unidades", "Venta neta"]],
        width="stretch",
        hide_index=True,
        column_config={"Fecha": st.column_config.DateColumn(format="DD/MM/YYYY"), "Unidades": st.column_config.NumberColumn(format="%,.0f"), "Venta neta": st.column_config.NumberColumn(format="$%,.2f")},
    )

with tab6:
    st.subheader("¿Cabe el pedido de esta semana en el forecast?")
    st.caption("Forecast pendiente = forecast del mes − facturación nacional. Las facturas de exportación (001-901) se muestran aparte y no consumen forecast. Todas las cantidades son unidades individuales.")
    saved_weekly_order = st.session_state.get(
        "current_weekly_order",
        pd.DataFrame(columns=["code", "ordered"]),
    )
    if not saved_weekly_order.empty:
        delivered_units = pd.to_numeric(
            saved_weekly_order.get("ordered", pd.Series(dtype=float)),
            errors="coerce",
        ).fillna(0).sum()
        notice_col, action_col = st.columns([3, 1])
        notice_col.info(
            f"Hay un pedido activo de {delivered_units:,.0f} unidades. "
            "Mientras siga activo aparecerá como 'Pedido por venir' en el dashboard."
        )
        if action_col.button(
            "✅ Marcar como entregado",
            type="primary",
            use_container_width=True,
            help="Quita el pedido por venir sin borrar facturas, forecast ni stock.",
        ):
            st.session_state.current_weekly_order = pd.DataFrame(columns=["code", "ordered"])
            st.session_state.active_bundle["weekly_order"] = pd.DataFrame(columns=["code", "ordered"])
            st.session_state.pop("current_weekly_order_signature", None)
            st.session_state.weekly_order_generation += 1
            st.session_state.storage_command = {
                "action": "save",
                "revision": uuid.uuid4().hex,
                "payload": pack_bundle(st.session_state.active_bundle),
            }
            st.session_state.storage_notice = (
                "Pedido marcado como entregado. 'Pedido por venir' ahora está en cero."
            )
            st.rerun()

    weekly_generation = st.session_state.weekly_order_generation
    entry_method = st.radio("Cómo ingresar el pedido", ["Subir PDF de clientes", "Foto pedido Coral", "Subir Excel o CSV", "Escribir pedido"], horizontal=True)
    weekly_order = pd.DataFrame(columns=["code", "ordered"])
    if entry_method == "Subir PDF de clientes":
        order_pdfs = st.file_uploader("Pedidos de TIA, El Rosado o Supermaxi (.pdf)", type="pdf", accept_multiple_files=True, key=f"weekly_order_pdfs_{weekly_generation}")
        st.caption("Puede cargar varios pedidos a la vez. La aplicación convierte cajas × unidades por caja y muestra los SKU para revisión antes de analizar.")
        if order_pdfs:
            try:
                pdf_lines, pdf_errors = parse_order_pdfs(order_pdfs, forecast_df, stock_df)
                fatal_pdf_errors = [message for message in pdf_errors if not message.startswith("AVISO_DUPLICADO:")]
                for message in pdf_errors:
                    if message.startswith("AVISO_DUPLICADO:"):
                        st.warning(message.replace("AVISO_DUPLICADO:", "⚠️ PDF repetido:", 1))
                    else:
                        st.error(message)
                if not pdf_lines.empty:
                    pdf_lines.insert(0, "Incluir", True)
                    st.write(f"Se leyeron **{len(pdf_lines)} líneas** de **{len(order_pdfs)} archivos**; total provisional: **{pdf_lines['Unidades pedidas'].sum():,.0f} unidades**.")
                    order_summary = (
                        pdf_lines.groupby(["Cliente", "Orden"], dropna=False)
                        .agg(Líneas=("Producto en pedido", "size"), Unidades=("Unidades pedidas", "sum"), Archivos=("Archivo", lambda values: ", ".join(sorted(set(map(str, values))))))
                        .reset_index()
                    )
                    st.caption(f"Pedidos distintos detectados: {len(order_summary)}")
                    st.dataframe(order_summary, width="stretch", hide_index=True)
                    st.caption("Rojo = producto cuyo SKU debe corregirse. Verde = SKU identificado. Desmarque 'Incluir' para quitar una línea del análisis sin borrar el archivo.")
                    pdf_review_key = f"pdf_order_review_{weekly_generation}"
                    review_edits = st.session_state.get(pdf_review_key, {}).get("edited_rows", {})
                    current_codes = pdf_lines["Código SKU"].fillna("").astype(str).str.strip().copy()
                    for row_index, changes in review_edits.items():
                        if "Código SKU" in changes:
                            current_codes.iloc[int(row_index)] = str(changes["Código SKU"] or "").strip()
                    needs_review = current_codes.map(lambda code: not re.fullmatch(r"\d{8}", code))
                    colored_lines = pdf_lines.style.apply(
                        lambda column: [
                            "background-color: #ffe2e2; color: #8b1010; font-weight: 700" if needs_review.iloc[position]
                            else "background-color: #e0f3e7; color: #176238"
                            for position in range(len(column))
                        ],
                        subset=["Producto en pedido", "Revisión"],
                    )
                    edited_lines = st.data_editor(
                        colored_lines, width="stretch", hide_index=True, num_rows="fixed",
                        key=pdf_review_key,
                        disabled=["Cliente", "Orden", "Producto en pedido", "Referencia cliente", "Cajas", "Unidades por caja", "Archivo", "Revisión"],
                        column_config={
                            "Incluir": st.column_config.CheckboxColumn(help="Desmarque para excluir esta línea del pedido", default=True),
                            "Código SKU": st.column_config.TextColumn(help="Código interno de 8 dígitos"),
                            "Unidades pedidas": st.column_config.NumberColumn(min_value=0, step=1),
                        },
                    )
                    included = edited_lines["Incluir"].fillna(False).astype(bool)
                    codes = edited_lines["Código SKU"].fillna("").astype(str).str.strip()
                    invalid = included & codes.map(lambda code: not re.fullmatch(r"\d{8}", code))
                    numeric_quantities = pd.to_numeric(edited_lines["Unidades pedidas"], errors="coerce")
                    invalid_quantities = included & (numeric_quantities.isna() | (numeric_quantities <= 0))
                    excluded_count = int((~included).sum())
                    if excluded_count:
                        st.info(f"Se excluyeron **{excluded_count} líneas**. No se sumarán ni bloquearán la validación.")
                    if invalid.any():
                        st.warning(f"Faltan o son inválidos {int(invalid.sum())} códigos SKU. Corríjalos en la tabla antes de obtener el resultado completo.")
                        st.write("**Productos que necesitan un código:**")
                        for _, pending in edited_lines.loc[invalid, ["Cliente", "Producto en pedido", "Referencia cliente"]].iterrows():
                            st.markdown(f":red[🔴 {pending['Producto en pedido']}] · {pending['Cliente']} · referencia {pending['Referencia cliente']}")
                    if invalid_quantities.any():
                        st.error(f"Revise {int(invalid_quantities.sum())} cantidades vacías o no positivas.")
                    if not invalid.any() and not invalid_quantities.any() and not fatal_pdf_errors:
                        weekly_order = prepare_weekly_order(edited_lines.loc[included], "Código SKU", "Unidades pedidas")
            except Exception as exc:
                st.error(f"No pude leer los PDF de pedidos: {exc}")
    elif entry_method == "Foto pedido Coral":
        coral_image = st.file_uploader(
            "Foto del pedido de Coral (.jpg, .jpeg o .png)",
            type=["jpg", "jpeg", "png"],
            key=f"coral_order_image_{weekly_generation}",
        )
        st.caption("La app leerá PRODUCTO + CANTIDAD, buscará el SKU más parecido en su forecast/stock y le permitirá corregirlo antes de usar el pedido.")
        if coral_image is not None:
            try:
                coral_lines, coral_ocr = read_coral_order_image(coral_image, forecast_df, stock_df)
                st.write(f"Se identificaron **{len(coral_lines)} líneas**; total provisional: **{coral_lines['Cantidad'].sum():,.0f} unidades**.")
                st.caption("Verde = SKU identificado automáticamente. Rojo = revise el SKU. Las cantidades también son editables.")

                needs_review = coral_lines["Código SKU"].fillna("").astype(str).str.fullmatch(r"\d{8}").eq(False)
                styled_coral = coral_lines.style.apply(
                    lambda column: [
                        "background-color: #ffe2e2; color: #8b1010; font-weight: 700" if needs_review.iloc[pos]
                        else "background-color: #e0f3e7; color: #176238"
                        for pos in range(len(column))
                    ],
                    subset=["Producto leído", "Revisión"],
                )
                edited_coral = st.data_editor(
                    styled_coral,
                    width="stretch",
                    hide_index=True,
                    num_rows="fixed",
                    key=f"coral_order_review_{weekly_generation}",
                    disabled=["Cliente", "Producto leído", "Producto identificado", "Coincidencia", "Revisión"],
                    column_config={
                        "Cantidad": st.column_config.NumberColumn(min_value=1, step=1, format="%,.0f"),
                        "Código SKU": st.column_config.TextColumn(help="Código interno de 8 dígitos"),
                        "Coincidencia": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0),
                    },
                )

                codes = edited_coral["Código SKU"].fillna("").astype(str).str.strip()
                quantities = pd.to_numeric(edited_coral["Cantidad"], errors="coerce")
                invalid_codes = ~codes.str.fullmatch(r"\d{8}")
                invalid_qty = quantities.isna() | (quantities <= 0)
                if invalid_codes.any():
                    st.warning(f"Revise {int(invalid_codes.sum())} SKU antes de usar el pedido de Coral.")
                if invalid_qty.any():
                    st.error(f"Revise {int(invalid_qty.sum())} cantidades.")
                if not invalid_codes.any() and not invalid_qty.any():
                    weekly_order = prepare_weekly_order(edited_coral, "Código SKU", "Cantidad")
            except Exception as exc:
                st.error(f"No pude leer la foto del pedido de Coral: {exc}")

    elif entry_method == "Subir Excel o CSV":
        order_file = st.file_uploader("Pedido semanal (.xlsx o .csv)", type=["xlsx", "csv"], key=f"weekly_order_file_{weekly_generation}")
        st.caption("El archivo debe incluir una columna de código de producto y otra de cantidad solicitada. Puede elegirlas abajo.")
        if order_file is not None:
            try:
                raw_order = pd.read_csv(order_file, sep=None, engine="python", dtype=str) if order_file.name.lower().endswith(".csv") else pd.read_excel(order_file, dtype=str)
                if len(raw_order.columns) < 2:
                    st.error("El pedido necesita al menos dos columnas: código y cantidad.")
                else:
                    cols = list(raw_order.columns)
                    code_guess = next((i for i, col in enumerate(cols) if any(term in str(col).lower() for term in ["cód", "cod", "sku"])), 0)
                    quantity_guess = next((i for i, col in enumerate(cols) if any(term in str(col).lower() for term in ["cant", "unid", "pedido"])), min(1, len(cols) - 1))
                    left, right = st.columns(2)
                    code_col = left.selectbox("Columna de código", cols, index=code_guess)
                    quantity_col = right.selectbox("Columna de cantidad", cols, index=quantity_guess)
                    if code_col == quantity_col:
                        st.error("Seleccione columnas distintas para código y cantidad.")
                    else:
                        weekly_order = prepare_weekly_order(raw_order, code_col, quantity_col)
            except Exception as exc:
                st.error(f"No pude leer el pedido: {exc}")
    else:
        typed_order = st.data_editor(
            pd.DataFrame({"Código": [""], "Cantidad": [None]}),
            num_rows="dynamic", hide_index=True, width="stretch", key=f"weekly_order_editor_{weekly_generation}",
            column_config={"Código": st.column_config.TextColumn(help="Código/SKU de 8 dígitos"), "Cantidad": st.column_config.NumberColumn(min_value=1, step=1)},
        )
        weekly_order = prepare_weekly_order(typed_order, "Código", "Cantidad")

    if not weekly_order.empty:
        order_signature = tuple(map(tuple, weekly_order[["code", "ordered"]].sort_values("code").to_numpy()))
        if st.session_state.get("current_weekly_order_signature") != order_signature:
            st.session_state.current_weekly_order = weekly_order[["code", "ordered"]].copy()
            st.session_state.current_weekly_order_signature = order_signature
            st.session_state.active_bundle["weekly_order"] = st.session_state.current_weekly_order.copy()
            st.session_state.storage_command = {"action": "save", "revision": uuid.uuid4().hex, "payload": pack_bundle(st.session_state.active_bundle)}
            st.rerun()
        order_analysis = analyze_weekly_order(weekly_order, forecast_df, stock_df, invoice_df)
        # El cuadro principal analiza solamente los SKU del pedido. El detalle debe
        # conservar el catálogo completo del forecast, incluso cuando el pedido no
        # incluya un producto o haya un filtro de semáforo activo.
        all_forecast_codes = forecast_df[["code"]].dropna().drop_duplicates().copy()
        all_forecast_codes = all_forecast_codes.loc[all_forecast_codes["code"].astype(str).str.strip().ne("")]
        all_forecast_order = all_forecast_codes.merge(weekly_order, on="code", how="left")
        all_forecast_order["ordered"] = pd.to_numeric(all_forecast_order["ordered"], errors="coerce").fillna(0)
        full_forecast_detail = analyze_weekly_order(all_forecast_order, forecast_df, stock_df, invoice_df)
        total_ordered = order_analysis["ordered"].sum()
        total_fitting = order_analysis["fits_forecast"].sum()
        total_outside = order_analysis["outside_forecast"].sum()
        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Pedido semanal", f"{total_ordered:,.0f} unidades")
        p2.metric("Cabe en el forecast", f"{total_fitting:,.0f} unidades")
        p3.metric("Sobre el forecast", f"{total_outside:,.0f} unidades")
        p4.metric("Cobertura del forecast", f"{total_fitting / total_ordered:.1%}")
        if total_outside:
            st.warning(f"El pedido supera el forecast pendiente en {total_outside:,.0f} unidades de {int((order_analysis['outside_forecast'] > 0).sum())} productos. Revise si debe ampliar el forecast o programar producción adicional.")
        else:
            st.success("Todo el pedido semanal cabe dentro del forecast aún no facturado.")
        missing_forecast = order_analysis["forecast"].isna().sum()
        if missing_forecast:
            st.warning(f"{missing_forecast} códigos del pedido no aparecen en el forecast; revise si deben incluirse.")
        st.caption("Semáforo: 🔴 sin forecast o pedido que lo supera · 🟡 queda hasta el 20% del forecast mensual · 🟢 queda más del 20%.")
        order_analysis["signal"] = order_analysis.apply(forecast_signal, axis=1)
        signal_options = ["Todos", "🔴 Sin forecast", "🟡 Queda poco", "🟢 Hay margen"]
        signal_filter = st.selectbox("Mostrar productos según forecast tras el pedido", signal_options, key="weekly_forecast_filter")
        if signal_filter != "Todos":
            order_analysis = order_analysis.loc[order_analysis["signal"] == signal_filter].copy()
        st.caption(f"Mostrando {len(order_analysis)} productos de {len(weekly_order)} códigos del pedido.")
        def show_units(value):
            if pd.isna(value) or value == 0:
                return "—"
            formatted = f"{value:,.3f}".rstrip("0").rstrip(".")
            return formatted.replace(",", "_").replace(".", ",").replace("_", ".")

        def order_result(row):
            if row["outside_forecast"] > 0:
                return f"Faltan {show_units(row['outside_forecast'])}"
            if row["forecast_after_order"] <= 0:
                return "Se agota"
            return f"Quedan {show_units(row['forecast_after_order'])}"

        order_analysis["result_label"] = order_analysis.apply(order_result, axis=1)
        forecast_table = order_analysis[["code", "product", "signal", "forecast", "sold", "forecast_remaining", "ordered", "result_label"]].rename(columns={
            "code": "Código", "product": "Producto", "signal": "Semáforo", "forecast": "Forecast mes", "sold": "Facturado", "forecast_remaining": "Forecast libre", "ordered": "Pedido", "result_label": "Resultado",
        })
        color_by_signal = {
            "🔴 Sin forecast": "background-color: #ffe1e1; color: #8b1010; font-weight: 700",
            "🟡 Queda poco": "background-color: #fff1c7; color: #795200; font-weight: 700",
            "🟢 Hay margen": "background-color: #dcf3e4; color: #176238; font-weight: 700",
        }
        if forecast_table.empty:
            st.info("No hay productos en esta categoría para el pedido cargado.")
        else:
            styled_forecast = forecast_table.style.format({column: show_units for column in ["Forecast mes", "Facturado", "Forecast libre", "Pedido"]}).apply(
                lambda column: [color_by_signal[forecast_table["Semáforo"].iloc[position]] for position in range(len(column))],
                subset=["Producto", "Semáforo", "Resultado"],
            )
            st.dataframe(
                styled_forecast,
                width="stretch", hide_index=True,
                column_config={"Código": st.column_config.TextColumn(width="small"), "Producto": st.column_config.TextColumn(width="large"), "Resultado": st.column_config.TextColumn(width="medium")},
            )
        with st.expander("Ver detalle completo de forecast, facturas y stock"):
            st.caption(f"Se muestran los {len(full_forecast_detail)} productos cargados en el forecast, aunque no estén incluidos en el pedido semanal.")
            detail_table = full_forecast_detail[["code", "product", "forecast", "normal", "export", "other", "sold", "forecast_remaining", "ordered", "outside_forecast", "forecast_after_order", "available"]].rename(columns={
                "code": "Código", "product": "Producto", "forecast": "Forecast del mes", "normal": "Facturado nacional", "export": "Exportación (no resta)", "other": "Otras facturas", "sold": "Aplicado al forecast", "forecast_remaining": "Forecast libre", "ordered": "Pedido", "outside_forecast": "Faltan", "forecast_after_order": "Quedan", "available": "Stock informado",
            })
            numeric_columns = detail_table.select_dtypes(include="number").columns
            st.dataframe(detail_table.style.format({column: show_units for column in numeric_columns}), width="stretch", hide_index=True, column_config={"Código": st.column_config.TextColumn()})
        st.caption("Que el pedido quepa en el forecast no garantiza entrega inmediata: el stock puede ser parcial porque hay producción bajo pedido. El pedido no se descuenta ni se factura automáticamente. Si ya aparece en las facturas cargadas, no lo ingrese otra vez.")
    else:
        st.info("Cargue los pedidos y confirme sus códigos y cantidades para comparar el pedido con el forecast pendiente.")

with tab7:
    st.subheader("Fill Rate: ¿cuánto entregamos de cada orden?")
    st.caption("La factura se concilia por número de orden de compra + SKU. Las órdenes que todavía no vencen se muestran 'En plazo' y no cuentan como incumplimiento.")

    reset_fill_key = f"fill_rate_reset_{company_slug}"
    fill_generation_key = f"fill_rate_generation_{company_slug}"
    fill_generation = st.session_state.get(fill_generation_key, 0)
    fill_widget_scope = f"{company_slug}_{fill_generation}"
    fill_review_key = f"fill_rate_order_review_{fill_widget_scope}"
    if st.button(f"Borrar datos de Fill Rate · {commercial_company}", key=f"open_{reset_fill_key}"):
        st.session_state[reset_fill_key] = True
    if st.session_state.get(reset_fill_key):
        st.warning(f"Se eliminarán las facturas y OC guardadas en Fill Rate de {commercial_company}. Podrás volver a cargar los PDF.")
        confirm_fill, cancel_fill = st.columns(2)
        if confirm_fill.button("Borrar facturas y OC", key=f"confirm_{reset_fill_key}", type="primary"):
            empty_fill = blank_bundle()
            active["fill_rate_invoices"] = empty_fill["fill_rate_invoices"]
            active["orders"] = empty_fill["orders"]
            active["fill_rate_use_commercial_invoices"] = False
            active["fill_rate_excluded_orders"] = None
            st.session_state.storage_command = {
                "action": "save", "revision": uuid.uuid4().hex, "payload": pack_bundle(active),
            }
            st.session_state[fill_generation_key] = fill_generation + 1
            st.session_state.pop(reset_fill_key, None)
            st.session_state.storage_notice = f"Fill Rate de {commercial_company} quedó vacío."
            st.rerun()
        if cancel_fill.button("Cancelar", key=f"cancel_{reset_fill_key}"):
            st.session_state.pop(reset_fill_key, None)
            st.rerun()

    st.markdown("#### 1. Facturas para conciliar")
    st.caption("Estas facturas se guardan únicamente para el Fill Rate. No cambian las ventas, el forecast ni el stock de las otras pestañas.")
    fill_rate_pdfs = st.file_uploader(
        "Cargar facturas del mes (.pdf)", type="pdf", accept_multiple_files=True, key=f"fill_rate_invoice_pdf_{fill_widget_scope}"
    )
    st.caption("Puede cargar varios PDF. El número de factura evita duplicados aunque repita un archivo acumulado.")
    if fill_rate_pdfs:
        try:
            parsed_fill_invoices = read_invoice_pdfs(fill_rate_pdfs)
            if parsed_fill_invoices.empty:
                st.error("No pude leer líneas de producto en los PDF seleccionados.")
            else:
                orders_read = int(parsed_fill_invoices.loc[parsed_fill_invoices["purchase_order"].ne(""), "invoice"].nunique())
                st.write(f"Se leyeron **{parsed_fill_invoices['invoice'].nunique()} facturas**, **{len(parsed_fill_invoices)} líneas** y **{orders_read} facturas con orden de compra**.")
                if st.button("Guardar facturas y conciliar", type="primary", key="save_fill_rate_invoices"):
                    combined_fill_invoices, accepted_fill_invoices, repeated_fill_ids, duplicate_fill_lines = merge_new_invoices(
                        local_fill_rate_invoices, parsed_fill_invoices
                    )
                    st.session_state.active_bundle["fill_rate_invoices"] = combined_fill_invoices
                    st.session_state.storage_command = {"action": "save", "revision": uuid.uuid4().hex, "payload": pack_bundle(st.session_state.active_bundle)}
                    st.session_state.storage_notice = (
                        f"Fill Rate actualizado: {accepted_fill_invoices['invoice'].nunique()} facturas nuevas. "
                        f"Se ignoraron {len(repeated_fill_ids)} facturas ya guardadas y {duplicate_fill_lines} líneas repetidas."
                    )
                    st.rerun()
        except Exception as exc:
            st.error(f"No pude leer las facturas para Fill Rate: {exc}")

    if not fill_rate_invoice_df.empty:
        saved_invoice_count = fill_rate_invoice_df["invoice"].nunique()
        saved_order_count = fill_rate_invoice_df.loc[fill_rate_invoice_df.get("purchase_order", "").ne(""), "invoice"].nunique() if "purchase_order" in fill_rate_invoice_df else 0
        st.success(f"Hay {saved_invoice_count} facturas guardadas para conciliar; {saved_order_count} incluyen número de orden de compra.")
    else:
        st.info("Todavía no hay facturas guardadas específicamente para el Fill Rate.")

    st.markdown("#### 2. Órdenes de compra")
    included_orders = orders_df
    excluded_orders = set()
    if commercial_company == "ZICO" or not orders_df.empty:
        saved_keys = orders_df.get("Orden", pd.Series(dtype=str)).map(canonical_order)
        order_labels = dict(zip(saved_keys, orders_df.get("Cliente", [])))
        if commercial_company == "ZICO":
            for order in ("4618910177", "5401522134"):
                order_labels.setdefault(order, "El Rosado")
        excluded_orders = active.get("fill_rate_excluded_orders")
        if excluded_orders is None:
            excluded_orders = [
                order for order in ("4618910177", "5401522134")
                if commercial_company == "ZICO" and order_labels.get(order) == "El Rosado"
            ]
        excluded_orders = set(excluded_orders).intersection(order_labels)
        exclusion_key = f"excluded_fill_orders_auto_{fill_widget_scope}"
        rosado_orders = {
            order for order in ("4618910177", "5401522134")
            if commercial_company == "ZICO" and order_labels.get(order) == "El Rosado"
        }
        if rosado_orders and st.button("Excluir las dos OC de El Rosado", disabled=rosado_orders <= excluded_orders):
            st.session_state[exclusion_key] = sorted(excluded_orders | rosado_orders)
        selected_exclusions = st.multiselect(
            "Excluir OC guardadas del Fill Rate",
            options=sorted(order_labels),
            default=None if exclusion_key in st.session_state else sorted(excluded_orders),
            format_func=lambda order: f"{order} · {order_labels[order]}",
            key=exclusion_key,
        )
        if set(selected_exclusions) != excluded_orders:
            active["fill_rate_excluded_orders"] = selected_exclusions
            st.session_state.storage_command = {
                "action": "save", "revision": uuid.uuid4().hex, "payload": pack_bundle(active),
            }
            st.rerun()
        if not orders_df.empty:
            included_orders = orders_df.loc[~saved_keys.isin(excluded_orders)]
        if excluded_orders:
            st.caption(f"{len(excluded_orders)} OC excluidas del cálculo. Puedes volver a incluirlas desde el selector.")
    st.caption("Para omitir una línea nueva al guardar, marca Excluir al importar. El selector de arriba controla las OC guardadas.")
    fill_review_key += "_" + "_".join(sorted(excluded_orders))
    historical_order_files = st.file_uploader(
        "Agregar órdenes de compra (.pdf)", type="pdf", accept_multiple_files=True, key=f"fill_rate_order_pdfs_{fill_widget_scope}"
    )
    st.caption("En este segundo cargador coloque solamente pedidos. Si aparece Facturas (41).pdf aquí, quítelo con la X.")
    if historical_order_files:
        try:
            imported_orders, import_errors = parse_order_pdfs(historical_order_files, forecast_df, stock_df)
            if import_errors:
                for message in import_errors:
                    st.warning(message)
            if not imported_orders.empty:
                imported_orders["Orden"] = imported_orders["Orden"].map(canonical_order)
                imported_orders = imported_orders.loc[~imported_orders["Orden"].isin(excluded_orders)].reset_index(drop=True)
                if imported_orders.empty:
                    st.info("Las OC de estos archivos están excluidas del cálculo.")
            if not imported_orders.empty:
                existing_ids = set(zip(orders_df.get("Cliente", []), orders_df.get("Orden", []).map(canonical_order) if not orders_df.empty else []))
                imported_orders["Ya guardada"] = imported_orders.apply(lambda row: (row["Cliente"], row["Orden"]) in existing_ids, axis=1)
                imported_orders["Excluir"] = False
                repeated_files = int(imported_orders["Ya guardada"].sum())
                # A Styler keeps showing the values parsed from the PDF unless we
                # reapply the data-editor changes before validating and coloring.
                review_edits = st.session_state.get(fill_review_key, {}).get("edited_rows", {})
                for row_index, changes in review_edits.items():
                    position = int(row_index)
                    if position >= len(imported_orders):
                        continue
                    for editable_column in ["Código SKU", "Unidades pedidas", "Excluir"]:
                        if editable_column in changes:
                            imported_orders.at[imported_orders.index[position], editable_column] = changes[editable_column]
                visible_codes = imported_orders["Código SKU"].fillna("").astype(str).str.strip()
                visible_quantities = pd.to_numeric(imported_orders["Unidades pedidas"], errors="coerce")
                visible_invalid = ~visible_codes.str.fullmatch(r"\d{8}") | visible_quantities.isna() | (visible_quantities <= 0)
                imported_orders.loc[~visible_invalid & imported_orders["Revisión"].str.contains("no identificado", case=False, na=False), "Revisión"] = "SKU corregido manualmente"

                def color_order_row(row):
                    if bool(row["Excluir"]):
                        return ["background-color:#eef0f3;color:#667085;text-decoration:line-through"] * len(row)
                    if visible_invalid.iloc[row.name]:
                        return ["background-color:#ffe1e1;color:#9b1c1c;font-weight:700"] * len(row)
                    if row["Ya guardada"]:
                        return ["background-color:#f2f4f7;color:#667085"] * len(row)
                    return ["background-color:#e0f3e7;color:#176238"] * len(row)

                review = st.data_editor(
                    imported_orders.style.apply(color_order_row, axis=1),
                    width="stretch", hide_index=True, num_rows="fixed", key=fill_review_key,
                    disabled=["Cliente", "Orden", "Fecha pedido", "Fecha inicio", "Fecha límite", "Producto en pedido", "Referencia cliente", "Cajas", "Unidades por caja", "Archivo", "Revisión", "Ya guardada"],
                    column_config={
                        "Fecha pedido": st.column_config.DateColumn(format="DD/MM/YYYY"), "Fecha inicio": st.column_config.DateColumn(format="DD/MM/YYYY"),
                        "Fecha límite": st.column_config.DateColumn(format="DD/MM/YYYY"), "Unidades pedidas": st.column_config.NumberColumn(format="%,.0f"),
                        "Código SKU": st.column_config.TextColumn(help="Código interno de 8 dígitos"),
                        "Excluir": st.column_config.CheckboxColumn("Excluir al importar", help="Omite esta línea nueva al guardar el pedido"),
                    },
                )
                # Use the edited cells explicitly as the source of truth. This
                # avoids a one-refresh delay when Streamlit receives the edit.
                for row_index, changes in st.session_state.get(fill_review_key, {}).get("edited_rows", {}).items():
                    position = int(row_index)
                    if position >= len(review):
                        continue
                    for editable_column in ["Código SKU", "Unidades pedidas", "Excluir"]:
                        if editable_column in changes:
                            review.at[review.index[position], editable_column] = changes[editable_column]
                excluded_count = int(review["Excluir"].fillna(False).astype(bool).sum())
                candidate = review.loc[~review["Ya guardada"] & ~review["Excluir"].fillna(False).astype(bool)].drop(columns=["Ya guardada", "Excluir"]).copy()
                candidate["Código SKU"] = candidate["Código SKU"].map(norm_code)
                invalid = candidate["Código SKU"].isna() | (pd.to_numeric(candidate["Unidades pedidas"], errors="coerce") <= 0)
                invalid_count = int(invalid.sum())
                valid_candidate = candidate.loc[~invalid].copy()
                if repeated_files:
                    st.info(f"{repeated_files} líneas pertenecen a órdenes ya guardadas y se ignorarán.")
                if excluded_count:
                    st.info(f"{excluded_count} líneas fueron excluidas y no entrarán al Fill Rate.")
                if invalid_count:
                    st.warning(f"{invalid_count} líneas todavía no tienen un SKU válido. Puede corregirlas o guardar ahora: se excluirán automáticamente del Fill Rate.")
                if valid_candidate.empty:
                    st.success("No hay líneas nuevas para guardar: ya estaban guardadas o fueron excluidas.")
                elif st.button("Guardar pedidos válidos y conciliar", type="primary", key="save_fill_rate_orders"):
                    line_key = ["Cliente", "Orden", "Código SKU", "Referencia cliente", "Unidades pedidas"]
                    valid_candidate = valid_candidate.drop_duplicates(line_key, keep="first")
                    combined_orders = pd.concat([orders_df, valid_candidate], ignore_index=True)
                    combined_orders = combined_orders.drop_duplicates(line_key, keep="first")
                    st.session_state.active_bundle["orders"] = combined_orders
                    st.session_state.storage_command = {"action": "save", "revision": uuid.uuid4().hex, "payload": pack_bundle(st.session_state.active_bundle)}
                    st.session_state.storage_notice = f"Se guardaron {valid_candidate['Orden'].nunique()} órdenes nuevas y se conciliaron con las facturas disponibles."
                    st.rerun()
        except Exception as exc:
            st.error(f"No pude leer las órdenes de compra: {exc}")

    if orders_df.empty:
        st.info("Cargue las órdenes de compra para comenzar la conciliación.")
    elif included_orders.empty:
        st.info("Todas las OC guardadas están excluidas del cálculo.")
    elif fill_rate_invoice_df.empty and not active.get("fill_rate_use_commercial_invoices", True):
        st.info("Cargue y guarde las facturas de Fill Rate para conciliar las órdenes de compra.")
    else:
        invoices_for_fill_rate = fill_rate_invoice_df
        if local_fill_rate_invoices.empty and active.get("fill_rate_use_commercial_invoices", True):
            invoices_for_fill_rate = central_operational_invoices(active["invoices"], commercial_company)
        order_summary, fill_detail = reconcile_fill_rate(included_orders, invoices_for_fill_rate, pd.Timestamp.today())

        # Visible diagnostics: distinguish "data loaded" from "data matched".
        order_keys = set(included_orders["Orden"].map(canonical_order)) - {""}
        invoice_order_keys = set(
            invoices_for_fill_rate.get("purchase_order", pd.Series(dtype=str)).map(canonical_order)
        ) - {""}
        matched_order_keys = order_keys & invoice_order_keys
        matched_lines = int((pd.to_numeric(fill_detail.get("Facturas", pd.Series(dtype=float)), errors="coerce").fillna(0) > 0).sum()) if not fill_detail.empty else 0

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("OC cargadas", f"{len(order_keys):,}")
        d2.metric("OC detectadas en facturas", f"{len(invoice_order_keys):,}")
        d3.metric("OC conciliadas", f"{len(matched_order_keys):,}")
        d4.metric("Líneas OC + SKU conciliadas", f"{matched_lines:,}")

        if order_keys and invoice_order_keys and not matched_order_keys:
            st.error(
                "Las órdenes y las facturas están cargadas, pero sus números de OC no están coincidiendo. "
                "La app ahora normaliza espacios y guiones; vuelva a guardar las facturas del Fill Rate "
                "para que se relean los números de OC con la corrección."
            )
        elif matched_order_keys and matched_lines == 0:
            st.warning(
                "Los números de OC sí coinciden, pero todavía no coincide ningún SKU dentro de esas órdenes. "
                "Revise los códigos SKU identificados en las órdenes de compra."
            )
        elif matched_lines > 0:
            st.success(
                f"Conciliación activa: {len(matched_order_keys)} OC y {matched_lines} líneas OC + SKU tienen facturación asociada."
            )

        expired = order_summary[order_summary["Estado_plazo"] == "Vencida"]
        active_orders = order_summary[order_summary["Estado_plazo"] == "En plazo"]
        final_rate = expired["Facturadas"].sum() / expired["Pedidas"].sum() if expired["Pedidas"].sum() else 0
        provisional_rate = active_orders["Facturadas"].sum() / active_orders["Pedidas"].sum() if active_orders["Pedidas"].sum() else 0
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("Fill Rate vencido", f"{final_rate:.1%}")
        f2.metric("Fill Rate en plazo", f"{provisional_rate:.1%}", help="Es provisional: estas órdenes todavía pueden entregarse")
        f3.metric("Órdenes incluidas", f"{order_summary['Orden'].nunique():,.0f}")
        f4.metric("Unidades pendientes", f"{order_summary['Pendientes'].sum():,.0f}")

        status_filter = st.multiselect("Mostrar", ["En plazo", "Completa", "Incumplida", "Revisar"], default=["En plazo", "Incumplida"])
        client_filter = st.multiselect("Cliente", sorted(order_summary["Cliente"].dropna().unique()), default=[])
        shown_orders = order_summary[order_summary["Resultado"].isin(status_filter)].copy()
        if client_filter:
            shown_orders = shown_orders[shown_orders["Cliente"].isin(client_filter)]
        shown_orders["Fill Rate"] = shown_orders["Fill_rate"].map(lambda value: f"{value:.1%}" if pd.notna(value) else "—")
        st.dataframe(
            shown_orders.rename(columns={"Fecha_limite":"Fecha límite", "Estado_plazo":"Plazo"})[["Cliente", "Orden", "Fecha límite", "Resultado", "Pedidas", "Facturadas", "Pendientes", "Fill Rate", "Productos"]],
            width="stretch", hide_index=True,
            column_config={"Fecha límite": st.column_config.DateColumn(format="DD/MM/YYYY"), "Pedidas": st.column_config.NumberColumn(format="%,.0f"), "Facturadas": st.column_config.NumberColumn(format="%,.0f"), "Pendientes": st.column_config.NumberColumn(format="%,.0f")},
        )

        if not shown_orders.empty:
            selected_order = st.selectbox("Ver conciliación producto por producto", shown_orders["Orden"].drop_duplicates().tolist())
            detail = fill_detail[fill_detail["Orden"] == selected_order].copy()
            detail["Fill Rate"] = detail["Fill_rate"].map(lambda value: f"{value:.1%}" if pd.notna(value) else "—")
            st.dataframe(
                detail.rename(columns={"Código SKU":"Código", "Unidades_pedidas":"Pedido", "Unidades_facturadas":"Facturado", "Ultima_factura":"Última factura"})[["Código", "Producto", "Pedido", "Facturado", "Pendiente", "Fill Rate", "Resultado", "Última factura"]],
                width="stretch", hide_index=True,
                column_config={"Código": st.column_config.TextColumn(), "Pedido": st.column_config.NumberColumn(format="%,.0f"), "Facturado": st.column_config.NumberColumn(format="%,.0f"), "Pendiente": st.column_config.NumberColumn(format="%,.0f"), "Última factura": st.column_config.DateColumn(format="DD/MM/YYYY")},
            )

        invoice_orders = set(invoices_for_fill_rate.get("purchase_order", pd.Series(dtype=str)).map(canonical_order)) - {""}
        saved_orders = set(orders_df["Orden"].map(canonical_order))
        unmatched = invoice_orders - saved_orders
        if unmatched:
            st.caption(f"Hay {len(unmatched)} órdenes mencionadas en facturas que todavía no están cargadas en esta pestaña.")

with tab8:
    st.subheader("Rentabilidad · Margen bruto")
    st.caption("Módulo independiente. Sus facturas y costos no cambian Forecast, Stock, Pedido semanal ni Fill Rate.")
    if st.session_state.get("profit_notice"):
        st.info(st.session_state.pop("profit_notice"))

    month_labels = {1:"Enero", 2:"Febrero", 3:"Marzo", 4:"Abril", 5:"Mayo", 6:"Junio", 7:"Julio", 8:"Agosto", 9:"Septiembre", 10:"Octubre", 11:"Noviembre", 12:"Diciembre"}
    now = pd.Timestamp.today()
    saved_months = sorted({key.split("::", 1)[0] for key in st.session_state.profit_store.get("months", {})}, reverse=True)
    default_month = f"{now.year:04d}-{now.month:02d}"
    month_options = sorted(set(saved_months + [default_month]), reverse=True)
    selected_month = st.selectbox(
        "Mes de rentabilidad",
        month_options,
        format_func=lambda key: f"{month_labels[int(key[5:7])]} {key[:4]}",
        key="profit_month",
    )
    selected_company = st.selectbox(
        "Empresa / portafolio",
        ["KARAY / ZICO", "DISLUB / EL PINO"],
        key="profit_company",
    )
    profit_store_key = selected_month if selected_company == "KARAY / ZICO" else f"{selected_month}::DISLUB_EL_PINO"
    month_name = f"{month_labels[int(selected_month[5:7])]} {selected_month[:4]}"
    saved_cut = st.session_state.profit_store.get("months", {}).get(profit_store_key, {"invoices": pd.DataFrame(), "costs": pd.DataFrame()})
    saved_profit_invoices = saved_cut.get("invoices", pd.DataFrame()).copy()
    saved_profit_costs = saved_cut.get("costs", pd.DataFrame()).copy()
    st.markdown(f"**Costos activos: {month_name} · {selected_company}**")

    up1, up2 = st.columns(2)
    with up1:
        profit_pdfs = st.file_uploader("Facturas para Rentabilidad (.pdf)", type="pdf", accept_multiple_files=True, key=f"profit_pdfs_{selected_month}")
        st.caption("Puede agregar facturas nuevas del mismo mes. Las ya procesadas no se duplicarán.")
    with up2:
        profit_cost_file = st.file_uploader("Costos del mes desde Odoo (.xlsx)", type="xlsx", key=f"profit_costs_{selected_month}")
        st.caption("Referencia Interna · Nombre · Costo · Unidad de Medida")

    profit_signature = (selected_month, selected_company, tuple(file_signature(file) for file in profit_pdfs or []), file_signature(profit_cost_file))
    if st.session_state.get("profit_validated_signature") != profit_signature:
        st.session_state.pop("profit_candidate", None)
        st.session_state.pop("profit_validation", None)

    if st.button("Prevalidar Rentabilidad", type="primary", key="validate_profit"):
        try:
            parsed = read_profitability_pdfs(profit_pdfs)
            existing_invoice_ids = set(saved_profit_invoices.get("invoice", pd.Series(dtype=str)).astype(str))
            repeated_invoice_ids = sorted(set(parsed.get("invoice", pd.Series(dtype=str)).astype(str)) & existing_invoice_ids)
            new_invoices = parsed[~parsed["invoice"].astype(str).isin(existing_invoice_ids)].copy() if not parsed.empty else parsed
            upload_duplicate_ids = (
                new_invoices.groupby("invoice")["source_file"].nunique().loc[lambda values: values > 1].index.tolist()
                if not new_invoices.empty and "source_file" in new_invoices else []
            )
            invoice_candidate = pd.concat([saved_profit_invoices, new_invoices], ignore_index=True)
            invoice_candidate = invoice_candidate.drop_duplicates(["invoice", "pdf_page", "line_no", "code"], keep="first") if not invoice_candidate.empty else invoice_candidate
            cost_candidate = read_profitability_costs(profit_cost_file) if profit_cost_file else saved_profit_costs.copy()
            month_period = pd.Period(selected_month, freq="M")
            outside_month = int((invoice_candidate["date"].dt.to_period("M") != month_period).sum()) if not invoice_candidate.empty else 0
            invoiced_codes = set(invoice_candidate.get("code", pd.Series(dtype=str)).dropna())
            all_duplicate_cost_codes = set(cost_candidate.loc[cost_candidate.duplicated("code", keep=False), "code"].dropna().unique()) if not cost_candidate.empty else set()
            all_zero_cost_codes = set(cost_candidate.loc[pd.to_numeric(cost_candidate.get("unit_cost"), errors="coerce").fillna(0).le(0), "code"].dropna().unique()) if not cost_candidate.empty else set()
            duplicate_cost_codes = sorted(all_duplicate_cost_codes & invoiced_codes)
            zero_cost_codes = sorted(all_zero_cost_codes & invoiced_codes)
            exp_codes = sorted(code for code in invoiced_codes if str(code).startswith("EXP"))
            valid_cost_codes = set(cost_candidate.loc[~cost_candidate["code"].isin(all_duplicate_cost_codes | all_zero_cost_codes), "code"]) if not cost_candidate.empty else set()
            missing_cost_codes = sorted(invoiced_codes - valid_cost_codes)
            errors = []
            if invoice_candidate.empty:
                errors.append("No existen facturas de Rentabilidad para este mes.")
            if cost_candidate.empty:
                errors.append("No existe un archivo de costos válido para este mes.")
            warnings = []
            if outside_month:
                warnings.append(f"{outside_month} líneas tienen fecha fuera de {month_name}; quedarán fuera de los resultados de este mes.")
            if repeated_invoice_ids:
                warnings.append(f"Se ignoraron {len(repeated_invoice_ids)} facturas que ya estaban guardadas.")
            if upload_duplicate_ids:
                warnings.append(f"El lote contiene {len(upload_duplicate_ids)} números de factura repetidos; se conservarán sus líneas una sola vez.")
            if duplicate_cost_codes:
                warnings.append(f"Hay {len(duplicate_cost_codes)} SKU facturados que están duplicados en costos; no se calculará su margen hasta corregirlos.")
            if zero_cost_codes:
                warnings.append(f"Hay {len(zero_cost_codes)} SKU facturados con costo cero o inválido.")
            if exp_codes:
                warnings.append(f"Hay {len(exp_codes)} códigos EXP facturados. Se mantendrán separados del SKU nacional.")
            negative_lines = int(((invoice_candidate.get("quantity", 0) < 0) | (invoice_candidate.get("net_sales", 0) < 0)).sum()) if not invoice_candidate.empty else 0
            if negative_lines:
                warnings.append(f"Se detectaron {negative_lines} líneas negativas; se tratarán como devoluciones/notas de crédito.")
            st.session_state.profit_validated_signature = profit_signature
            st.session_state.profit_validation = {"errors": errors, "warnings": warnings, "missing": missing_cost_codes, "duplicates": duplicate_cost_codes, "zero": zero_cost_codes, "new_invoices": int(new_invoices['invoice'].nunique()) if not new_invoices.empty else 0}
            if not errors:
                st.session_state.profit_candidate = {"month": selected_month, "store_key": profit_store_key, "company": selected_company, "invoices": invoice_candidate, "costs": cost_candidate}
        except Exception as exc:
            st.session_state.profit_validation = {"errors": [f"No pude prevalidar Rentabilidad: {exc}"], "warnings": [], "missing": [], "duplicates": [], "zero": [], "new_invoices": 0}
            st.session_state.pop("profit_candidate", None)

    profit_validation = st.session_state.get("profit_validation")
    if profit_validation:
        if profit_validation["errors"]:
            for message in profit_validation["errors"]:
                st.error(message)
        else:
            st.success(f"Prevalidación completa. Facturas nuevas: {profit_validation['new_invoices']:,}.")
        for message in profit_validation["warnings"]:
            st.warning(message)
        if profit_validation.get("missing"):
            st.error(f"{len(profit_validation['missing'])} SKU facturados no tienen un costo válido. No se asumirá costo cero.")

    if st.button("Guardar / actualizar Rentabilidad", disabled="profit_candidate" not in st.session_state, key="save_profit"):
        candidate = st.session_state.profit_candidate
        st.session_state.profit_store.setdefault("months", {})[candidate["store_key"]] = {"invoices": candidate["invoices"], "costs": candidate["costs"]}
        st.session_state.profit_storage_loaded = True
        st.session_state.profit_storage_command = {"action": "save", "revision": uuid.uuid4().hex, "payload": pack_profit_store(st.session_state.profit_store)}
        st.session_state.pop("profit_candidate", None)
        st.session_state.pop("profit_validation", None)
        st.rerun()

    saved_cut = st.session_state.profit_store.get("months", {}).get(profit_store_key)
    if not saved_cut or saved_cut.get("invoices", pd.DataFrame()).empty or saved_cut.get("costs", pd.DataFrame()).empty:
        st.info("Seleccione el mes, cargue facturas y costos, prevalide y guarde para ver la rentabilidad.")
    else:
        month_invoices = saved_cut["invoices"].copy()
        month_invoices = month_invoices[month_invoices["date"].dt.to_period("M") == pd.Period(selected_month, freq="M")]
        month_costs = saved_cut["costs"].copy()
        calculated = profitability_lines(month_invoices, month_costs)
        all_codes = calculated["code"].nunique()
        found_codes = calculated.loc[calculated["unit_cost"].notna() & calculated["unit_cost"].gt(0), "code"].nunique()
        missing_table = calculated[calculated["unit_cost"].isna() | calculated["unit_cost"].le(0)].groupby("code", as_index=False).agg(Producto=("product", "first"), Unidades=("quantity", "sum"), Venta_afectada=("net_sales", "sum"))
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("SKU facturados", f"{all_codes:,}")
        v2.metric("SKU con costo", f"{found_codes:,}")
        v3.metric("SKU sin costo", f"{all_codes - found_codes:,}")
        v4.metric("Cobertura de costos", f"{found_codes / all_codes:.1%}" if all_codes else "0,0%")
        if not missing_table.empty:
            st.error("Existen ventas sin costo válido. Estas líneas no entran en utilidad ni margen hasta que se cargue el costo correcto.")
            st.dataframe(missing_table.rename(columns={"code":"SKU sin costo", "Venta_afectada":"Venta afectada"}), hide_index=True, width="stretch", column_config={"Venta afectada": st.column_config.NumberColumn(format="$%,.2f"), "Unidades": st.column_config.NumberColumn(format="%,.2f")})

        valid = calculated[calculated["unit_cost"].notna() & calculated["unit_cost"].gt(0)].copy()
        if not valid.empty:
            st.caption("Los KPI de margen incluyen únicamente líneas con costo válido. El indicador de cobertura muestra qué parte del catálogo facturado pudo calcularse.")
            clients = sorted(valid["customer"].dropna().unique())
            fc1, fc2, fc3 = st.columns(3)
            selected_clients = fc1.multiselect("Cliente", clients, key="profit_client_filter")
            sku_search = fc2.text_input("Buscar SKU o producto", key="profit_search")
            invoice_types = fc3.multiselect("Tipo de factura", ["Nacional", "Exportación", "Otra"], default=["Nacional", "Exportación", "Otra"], key="profit_invoice_type")
            min_date, max_date = valid["date"].min().date(), valid["date"].max().date()
            date_range = st.date_input("Fecha", value=(min_date, max_date), min_value=min_date, max_value=max_date, key="profit_dates")
            margin_low = st.number_input("Límite crítico (%)", value=15.0, step=1.0, key="margin_critical")
            margin_good = st.number_input("Límite saludable (%)", value=25.0, step=1.0, key="margin_good")
            margin_range = st.slider("Rango de margen (%)", min_value=-100, max_value=100, value=(-100, 100), key="profit_margin_range")
            filtered = valid[valid["invoice_type"].isin(invoice_types)].copy()
            if selected_clients:
                filtered = filtered[filtered["customer"].isin(selected_clients)]
            if sku_search:
                filtered = filtered[filtered["code"].str.contains(sku_search, case=False, na=False) | filtered["product"].str.contains(sku_search, case=False, na=False)]
            if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
                filtered = filtered[filtered["date"].dt.date.between(date_range[0], date_range[1])]
            filtered_margin = filtered["gross_margin"] * 100
            filtered = filtered[filtered_margin.between(margin_range[0], margin_range[1])]

            net_total, cost_total, profit_total = filtered["net_sales"].sum(), filtered["cost_of_sales"].sum(), filtered["gross_profit"].sum()
            margin_total = profit_total / net_total if net_total else pd.NA
            def summarize_skus(source):
                summary = source.groupby(["code", "invoice_type"], as_index=False).agg(product=("product", "first"), Unidades=("quantity", "sum"), Venta=("net_sales", "sum"), Venta_lista=("gross_before_discount", "sum"), Descuento_valor=("discount_amount", "sum"), Costo_unitario=("unit_cost", "first"), Costo_vendido=("cost_of_sales", "sum"), Utilidad=("gross_profit", "sum"))
                summary["Precio_promedio"] = summary["Venta"] / summary["Unidades"].replace(0, pd.NA)
                summary["Descuento_promedio"] = summary["Descuento_valor"] / summary["Venta_lista"].replace(0, pd.NA)
                summary["Margen"] = summary["Utilidad"] / summary["Venta"].replace(0, pd.NA)
                summary["Semáforo"] = summary["Margen"].map(
                    lambda value: "🔴 Pérdida" if value < 0 else "🟠 Crítico" if value <= margin_low / 100 else "🟡 Revisar" if value <= margin_good / 100 else "🟢 Saludable"
                )
                return summary

            sku_base = summarize_skus(filtered)
            critical_skus = sku_base[
                (sku_base["Margen"] >= 0)
                & (sku_base["Margen"] <= margin_low / 100)
            ].copy()
            loss_skus = sku_base[sku_base["Margen"] < 0].copy()

            # Four wider cards keep the complete monetary values visible.
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Venta neta", f"${net_total:,.2f}")
            k2.metric("Costo de venta", f"${cost_total:,.2f}")
            k3.metric("Utilidad bruta", f"${profit_total:,.2f}")
            k4.metric("Margen bruto", f"{margin_total:.1%}" if pd.notna(margin_total) else "—")

            risk_left, risk_right = st.columns(2)
            if risk_left.button(
                f"🟠 Revisar {len(critical_skus):,} SKU con margen crítico",
                use_container_width=True,
                disabled=critical_skus.empty,
                key="show_critical_profit_skus",
            ):
                st.session_state.profit_risk_view = "critical"
            if risk_right.button(
                f"🔴 Revisar {len(loss_skus):,} SKU con pérdida",
                use_container_width=True,
                disabled=loss_skus.empty,
                key="show_loss_profit_skus",
            ):
                st.session_state.profit_risk_view = "loss"

            risk_mode = st.session_state.get("profit_risk_view")
            risk_source = critical_skus if risk_mode == "critical" else loss_skus
            if risk_mode in {"critical", "loss"} and not risk_source.empty:
                with st.container(border=True):
                    detail_title = (
                        f"Detalle de {len(risk_source):,} SKU con margen crítico"
                        if risk_mode == "critical"
                        else f"Detalle de {len(risk_source):,} SKU con pérdida"
                    )
                    title_col, close_col = st.columns([6, 1])
                    title_col.subheader(detail_title)
                    if close_col.button("Cerrar", key="close_profit_risk_view", use_container_width=True):
                        st.session_state.pop("profit_risk_view", None)
                        st.rerun()

                    risk_show = risk_source.sort_values("Margen").rename(columns={
                        "code": "Código",
                        "product": "Producto",
                        "invoice_type": "Tipo de venta",
                        "Unidades": "Unidades vendidas",
                        "Venta": "Venta neta $",
                        "Costo_vendido": "Costo vendido $",
                        "Utilidad": "Utilidad bruta $",
                        "Margen": "Margen bruto %",
                    })
                    risk_show = risk_show[[
                        "Código", "Producto", "Tipo de venta", "Semáforo",
                        "Unidades vendidas", "Venta neta $", "Costo vendido $",
                        "Utilidad bruta $", "Margen bruto %",
                    ]]
                    risk_show["Margen bruto %"] = risk_show["Margen bruto %"].map(
                        lambda value: f"{value:.1%}" if pd.notna(value) else "—"
                    )
                    st.dataframe(
                        risk_show,
                        hide_index=True,
                        width="stretch",
                        height=min(430, 80 + 36 * len(risk_show)),
                        column_config={
                            "Producto": st.column_config.TextColumn(width="large"),
                            "Unidades vendidas": st.column_config.NumberColumn(format="%,.2f"),
                            "Venta neta $": st.column_config.NumberColumn(format="$%,.2f"),
                            "Costo vendido $": st.column_config.NumberColumn(format="$%,.2f"),
                            "Utilidad bruta $": st.column_config.NumberColumn(format="$%,.2f"),
                        },
                    )

            view1, view2, view3, view4 = st.tabs(["Por SKU", "Por cliente", "Cliente × SKU", "Top y Bottom"])
            with view1:
                sort_col, type_col, sku_client_col = st.columns([2, 1, 1.5])
                sort_label = sort_col.selectbox("Ordenar por", ["Venta", "Utilidad", "Margen", "Unidades"], key="profit_sort")
                sku_type_filter = type_col.selectbox("Mostrar tipo de venta", ["Todos", "Nacional", "Exportación", "Otra"], key="profit_sku_type_filter")
                sku_client_filter = sku_client_col.selectbox("Cliente", ["Todos"] + sorted(filtered["customer"].dropna().unique().tolist()), key="profit_sku_client_filter")
                st.caption("Cada SKU aparece separado por tipo de venta. Las filas de exportación se resaltan porque pueden tener un descuento comercial adicional.")
                sku_source = filtered if sku_client_filter == "Todos" else filtered[filtered["customer"] == sku_client_filter]
                sku_view = summarize_skus(sku_source)
                if sku_type_filter != "Todos":
                    sku_view = sku_view[sku_view["invoice_type"] == sku_type_filter]
                sku_show = sku_view.sort_values(sort_label, ascending=False).rename(columns={"code":"Código", "product":"Producto", "invoice_type":"Tipo de venta", "Precio_promedio":"Precio promedio real", "Descuento_promedio":"Descuento promedio %", "Costo_unitario":"Costo unitario", "Costo_vendido":"Costo vendido $", "Utilidad":"Utilidad bruta $", "Margen":"Margen bruto %", "Venta":"Venta neta $", "Unidades":"Unidades vendidas"})
                sku_show = sku_show[["Código", "Producto", "Tipo de venta", "Semáforo", "Unidades vendidas", "Venta neta $", "Precio promedio real", "Descuento promedio %", "Costo unitario", "Costo vendido $", "Utilidad bruta $", "Margen bruto %"]]
                sku_show["Descuento promedio %"] = sku_show["Descuento promedio %"].map(lambda value: f"{value:.1%}" if pd.notna(value) else "—")
                sku_show["Margen bruto %"] = sku_show["Margen bruto %"].map(lambda value: f"{value:.1%}" if pd.notna(value) else "—")
                styled_sku = sku_show.style.apply(
                    lambda row: ["background-color: #fff3cd; color: #7a4b00; font-weight: 600"] * len(row) if row["Tipo de venta"] == "Exportación" else [""] * len(row),
                    axis=1,
                )
                st.dataframe(styled_sku, hide_index=True, width="stretch", column_config={"Producto":st.column_config.TextColumn(width="large"), "Venta neta $":st.column_config.NumberColumn(format="$%,.2f"), "Precio promedio real":st.column_config.NumberColumn(format="$%,.4f"), "Costo unitario":st.column_config.NumberColumn(format="$%,.5f"), "Costo vendido $":st.column_config.NumberColumn(format="$%,.2f"), "Utilidad bruta $":st.column_config.NumberColumn(format="$%,.2f")})
            client_base = filtered.groupby("customer", as_index=False).agg(Venta=("net_sales", "sum"), Costo=("cost_of_sales", "sum"), Utilidad=("gross_profit", "sum"), Unidades=("quantity", "sum"))
            client_base["Margen"] = client_base["Utilidad"] / client_base["Venta"].replace(0, pd.NA)
            with view2:
                client_show = client_base.rename(columns={"customer":"Cliente", "Venta":"Venta neta", "Costo":"Costo vendido", "Utilidad":"Utilidad bruta", "Margen":"Margen bruto %"}).sort_values("Utilidad bruta", ascending=False)
                client_show["Margen bruto %"] = client_show["Margen bruto %"].map(lambda value: f"{value:.1%}" if pd.notna(value) else "—")
                st.dataframe(client_show, hide_index=True, width="stretch", column_config={"Venta neta":st.column_config.NumberColumn(format="$%,.2f"), "Costo vendido":st.column_config.NumberColumn(format="$%,.2f"), "Utilidad bruta":st.column_config.NumberColumn(format="$%,.2f")})
                chart_data = client_base.melt(id_vars="customer", value_vars=["Venta", "Utilidad"], var_name="Indicador", value_name="Dólares")
                st.plotly_chart(px.bar(chart_data, x="customer", y="Dólares", color="Indicador", barmode="group", title="Venta neta vs. utilidad bruta por cliente"), width="stretch")
            with view3:
                mode = st.radio("Comparar", ["SKU dentro de un cliente", "Un SKU entre clientes"], horizontal=True, key="profit_cross_mode")
                if mode == "SKU dentro de un cliente":
                    chosen = st.selectbox("Cliente", sorted(filtered["customer"].unique()), key="profit_cross_client")
                    cross = filtered[filtered["customer"] == chosen].groupby(["code", "invoice_type"], as_index=False).agg(product=("product", "first"), Unidades=("quantity", "sum"), Venta=("net_sales", "sum"), Costo=("cost_of_sales", "sum"), Utilidad=("gross_profit", "sum"))
                else:
                    sku_choices = sku_base.assign(label=lambda frame: frame["code"] + " · " + frame["product"]).drop_duplicates("label")
                    chosen_label = st.selectbox("SKU", sku_choices["label"].tolist(), key="profit_cross_sku")
                    chosen_code = chosen_label.split(" · ", 1)[0]
                    cross = filtered[filtered["code"] == chosen_code].groupby(["customer", "invoice_type"], as_index=False).agg(Unidades=("quantity", "sum"), Venta=("net_sales", "sum"), Costo=("cost_of_sales", "sum"), Utilidad=("gross_profit", "sum"))
                cross["Margen"] = cross["Utilidad"] / cross["Venta"].replace(0, pd.NA)
                cross_show = cross.copy()
                cross_show["Margen"] = cross_show["Margen"].map(lambda value: f"{value:.1%}" if pd.notna(value) else "—")
                st.dataframe(cross_show, hide_index=True, width="stretch", column_config={"Venta":st.column_config.NumberColumn(format="$%,.2f"), "Costo":st.column_config.NumberColumn(format="$%,.2f"), "Utilidad":st.column_config.NumberColumn(format="$%,.2f")})
            with view4:
                top_left, top_right = st.columns(2)
                top_left.markdown("**Top 10 SKU por utilidad bruta**")
                top_left.dataframe(sku_base.nlargest(10, "Utilidad")[["code", "product", "Utilidad"]], hide_index=True, width="stretch")
                top_right.markdown("**Bottom 10 SKU por margen bruto**")
                bottom_sku = sku_base.nsmallest(10, "Margen")[["code", "product", "invoice_type", "Margen"]].copy()
                bottom_sku["Margen"] = bottom_sku["Margen"].map(lambda value: f"{value:.1%}" if pd.notna(value) else "—")
                top_right.dataframe(bottom_sku, hide_index=True, width="stretch")
                ctop, cbottom = st.columns(2)
                ctop.markdown("**Top clientes por utilidad**")
                ctop.dataframe(client_base.nlargest(10, "Utilidad")[["customer", "Utilidad"]], hide_index=True, width="stretch")
                cbottom.markdown("**Clientes con menor margen**")
                bottom_clients = client_base.nsmallest(10, "Margen")[["customer", "Margen"]].copy()
                bottom_clients["Margen"] = bottom_clients["Margen"].map(lambda value: f"{value:.1%}" if pd.notna(value) else "—")
                cbottom.dataframe(bottom_clients, hide_index=True, width="stretch")

with tab9:
    st.markdown(
        f'<div class="close-title"><h2>🧾 Cierre de mes {commercial_company}</h2><p>La historia sencilla del mes: cuánto vendimos, cuánto ganamos y qué debemos mejorar.</p></div>',
        unsafe_allow_html=True,
    )
    if st.session_state.get("close_notice"):
        st.info(st.session_state.pop("close_notice"))

    st.markdown("**📥 Cargar ventas del cierre desde Odoo**")
    st.caption(
        "Puede cargar el Excel de Asiento contable (account.move). Primero lo revisamos; "
        "no reemplaza ningún cierre guardado hasta que pulse “Guardar este cierre”."
    )
    close_move_file = st.file_uploader(
        "Asientos contables del mes (.xlsx)",
        type="xlsx",
        key=f"close_account_move_{st.session_state.upload_generation}",
        help="Use un archivo que contenga solamente un mes.",
    )
    uploaded_close_lines, uploaded_close_summary = None, None
    if close_move_file:
        try:
            uploaded_close_lines, uploaded_close_summary = read_account_move_close(close_move_file)
            summary = uploaded_close_summary
            st.success(
                f"Archivo listo: {summary['commercial']:,} documentos comerciales publicados · "
                f"venta comercial ${summary['commercial_total']:,.2f}."
            )
            check_cols = st.columns(4)
            check_cols[0].metric("Mes detectado", pd.Period(summary["month"], freq="M").strftime("%B %Y").capitalize())
            check_cols[1].metric("Publicados", f"{summary['published']:,}")
            check_cols[2].metric("Cancelados excluidos", f"{summary['cancelled']:,}")
            check_cols[3].metric("DISLUB excluido", f"${summary['excluded_dislub']:,.2f}")
            st.info(
                "Este reporte permite cerrar ventas y comparar clientes. Como no trae líneas de productos, "
                "la comparación producto por producto seguirá tomando los PDF cargados en Rentabilidad."
            )
        except Exception as exc:
            st.error(f"No pude validar este archivo: {exc}")

    close_month_names = {1:"Enero", 2:"Febrero", 3:"Marzo", 4:"Abril", 5:"Mayo", 6:"Junio", 7:"Julio", 8:"Agosto", 9:"Septiembre", 10:"Octubre", 11:"Noviembre", 12:"Diciembre"}
    current_close_month = cutoff.strftime("%Y-%m")
    saved_closures = st.session_state.close_store.get("months", {})
    uploaded_close_month = uploaded_close_summary["month"] if uploaded_close_summary else None
    close_month_options = sorted(set(saved_closures) | {current_close_month} | ({uploaded_close_month} if uploaded_close_month else set()), reverse=True)
    selected_close_month = st.selectbox(
        "¿Qué mes quieres revisar?",
        close_month_options,
        format_func=lambda key: f"{close_month_names[int(key[5:7])]} {key[:4]}",
        key="selected_close_month",
    )
    saved_snapshot = saved_closures.get(selected_close_month)
    is_live_month = selected_close_month == current_close_month or selected_close_month == uploaded_close_month

    if is_live_month:
        setup_left, setup_right = st.columns([2, 1])
        budget_default = float((saved_snapshot or {}).get("budget", company_monthly_budgets.get(selected_close_month, 0)))
        monthly_budget = setup_left.number_input(
            "🎯 Presupuesto de venta del mes ($)",
            min_value=0.0,
            value=budget_default,
            step=1000.0,
            help="Es la meta de dinero que esperábamos vender.",
            key=f"close_budget_{selected_close_month}",
        )
        profit_cut = st.session_state.profit_store.get("months", {}).get(selected_close_month)
        if uploaded_close_lines is not None and selected_close_month == uploaded_close_month:
            close_invoices = uploaded_close_lines
            close_costs = pd.DataFrame()
            source_message = "Usamos el archivo de asientos contables validado. Los cancelados y DISLUB quedan excluidos."
        elif profit_cut and not profit_cut.get("invoices", pd.DataFrame()).empty:
            close_invoices = profit_cut["invoices"]
            close_costs = profit_cut.get("costs", pd.DataFrame())
            source_message = "Usamos las facturas y costos guardados en Rentabilidad."
        else:
            close_invoices = active["invoices"]
            close_costs = pd.DataFrame()
            source_message = "Usamos las facturas del corte comercial. Carga Rentabilidad para incluir costos y notas de crédito con mayor precisión."
        live_snapshot = build_close_snapshot(selected_close_month, monthly_budget, close_invoices, close_costs)
        setup_right.markdown("**Fuente del cierre**")
        setup_right.caption(source_message)
        use_live_snapshot = setup_right.toggle(
            "Ver borrador actualizado",
            value=not bool(saved_snapshot),
            help="Apágalo para ver exactamente el cierre que quedó guardado.",
            key=f"live_close_{selected_close_month}",
        )
        if live_snapshot and use_live_snapshot and setup_right.button(
            "🔒 Guardar este cierre",
            type="primary",
            use_container_width=True,
            key="save_month_close",
        ):
            st.session_state.close_store.setdefault("months", {})[selected_close_month] = live_snapshot
            st.session_state.close_storage_loaded = True
            st.session_state.close_storage_command = {
                "action": "save",
                "revision": uuid.uuid4().hex,
                "payload": pack_close_store(st.session_state.close_store),
            }
            st.session_state.close_notice = f"Cierre de {close_month_names[int(selected_close_month[5:7])]} guardado. Ya no cambiará solo."
            st.rerun()
        snapshot = live_snapshot if use_live_snapshot or not saved_snapshot else saved_snapshot
        if saved_snapshot:
            st.caption("🔒 Este mes ya tiene un cierre guardado. Activa “Ver borrador actualizado” únicamente si deseas revisarlo y reemplazarlo.")
    else:
        snapshot = saved_snapshot
        st.success("🔒 Este es un cierre histórico guardado. No cambia cuando cargas información de otro mes.")

    if not snapshot:
        st.warning("Todavía no hay facturas para construir el cierre de este mes.")
    else:
        period = pd.Period(selected_close_month, freq="M")
        previous_key = (period - 1).strftime("%Y-%m")
        prior_year_key = (period - 12).strftime("%Y-%m")
        previous_snapshot = saved_closures.get(previous_key)
        prior_year_snapshot = saved_closures.get(prior_year_key)

        def money(value):
            return f"${float(value or 0):,.2f}"

        def growth(current, previous):
            previous_value = float((previous or {}).get("net_sales", 0))
            return (float(current or 0) / previous_value - 1) if previous_value else None

        def close_card(column, emoji, label, value, hint, color):
            column.markdown(
                f'<div class="close-card {color}"><div class="emoji">{emoji}</div><div class="label">{label}</div><div class="value">{value}</div><div class="hint">{hint}</div></div>',
                unsafe_allow_html=True,
            )

        month_growth = growth(snapshot["net_sales"], previous_snapshot)
        year_growth = growth(snapshot["net_sales"], prior_year_snapshot)
        compliance = snapshot["net_sales"] / snapshot["budget"] if snapshot.get("budget") else None

        st.subheader("1. Primero: ¿cuánto dinero vendimos?")
        st.caption("Piensa en una alcancía: entra dinero por facturas, sale dinero por devoluciones y lo que queda es la venta real.")
        money_cols = st.columns(3)
        close_card(money_cols[0], "🧾", "Facturas emitidas", money(snapshot["billed"]), "Todo lo que se facturó.", "close-blue")
        close_card(money_cols[1], "↩️", "Notas de crédito", money(snapshot["credits"]), "Dinero que se devolvió o corrigió.", "close-red")
        close_card(money_cols[2], "💰", "Venta comercial neta", money(snapshot["net_sales"]), "Facturas menos notas de crédito.", "close-green")

        st.subheader("2. ¿Cumplimos la meta?")
        goal_cols = st.columns(4)
        close_card(goal_cols[0], "🎯", "Meta del mes", money(snapshot["budget"]), "Lo que queríamos vender.", "close-blue")
        close_card(
            goal_cols[1], "🏁", "Meta cumplida",
            f"{compliance:.1%}" if compliance is not None else "Falta meta",
            "100% significa que llegamos.",
            "close-green" if compliance is not None and compliance >= 1 else "close-yellow",
        )
        close_card(
            goal_cols[2], "📅", "Contra el mes anterior",
            f"{month_growth:+.1%}" if month_growth is not None else "Sin historia",
            "Compara con el cierre anterior.",
            "close-green" if month_growth is not None and month_growth >= 0 else "close-red" if month_growth is not None else "close-blue",
        )
        close_card(
            goal_cols[3], "🗓️", "Contra el año anterior",
            f"{year_growth:+.1%}" if year_growth is not None else "Sin historia",
            "Compara el mismo mes de otro año.",
            "close-green" if year_growth is not None and year_growth >= 0 else "close-red" if year_growth is not None else "close-blue",
        )

        st.subheader("3. ¿La venta dejó ganancia?")
        profit_cols = st.columns(5)
        if snapshot.get("has_profitability"):
            close_card(profit_cols[0], "🏭", "Costo de lo vendido", money(snapshot["cost"]), "Lo que costaron los productos.", "close-yellow")
            close_card(profit_cols[1], "🪙", "Ganancia bruta", money(snapshot["profit"]), "Venta menos costo.", "close-green" if snapshot["profit"] >= 0 else "close-red")
            close_card(profit_cols[2], "📊", "Margen bruto", f"{snapshot['margin']:.1%}" if snapshot.get("margin") is not None else "—", "Ganancia por cada dólar vendido.", "close-blue")
            close_card(profit_cols[3], "🟠", "SKU críticos", f"{snapshot['critical_skus']:,}", "Ganan 15% o menos.", "close-yellow")
            close_card(profit_cols[4], "🔴", "SKU con pérdida", f"{snapshot['loss_skus']:,}", "Se vendieron perdiendo dinero.", "close-red")
        else:
            st.info("Para ver costo, ganancia y margen, primero guarda las facturas y costos en la pestaña Rentabilidad.")

        st.subheader("4. ¿De dónde vino la venta?")
        channel_data = pd.DataFrame({
            "Canal": ["Venta nacional", "Exportación", "Otra"],
            "Venta": [snapshot["national"], snapshot["exports"], snapshot["other"]],
        })
        channel_data = channel_data[channel_data["Venta"].abs() > .01]
        channel_col, comparison_col = st.columns(2)
        if not channel_data.empty:
            channel_fig = px.pie(
                channel_data, names="Canal", values="Venta", hole=.55,
                color="Canal", color_discrete_map={"Venta nacional":"#277da1", "Exportación":"#43aa8b", "Otra":"#f4b942"},
            )
            channel_fig.update_traces(textposition="inside", textinfo="percent+label")
            channel_fig.update_layout(title="Cada $100 vendidos, ¿de qué canal vinieron?", showlegend=False, height=360)
            channel_col.plotly_chart(channel_fig, width="stretch")

        comparison_rows = [{"Mes": f"{close_month_names[period.month]} {period.year}", "Venta": snapshot["net_sales"]}]
        if previous_snapshot:
            previous_period = period - 1
            comparison_rows.append({"Mes": f"{close_month_names[previous_period.month]} {previous_period.year}", "Venta": previous_snapshot["net_sales"]})
        if prior_year_snapshot:
            comparison_rows.append({"Mes": f"{close_month_names[period.month]} {period.year - 1}", "Venta": prior_year_snapshot["net_sales"]})
        comparison_data = pd.DataFrame(comparison_rows)
        comparison_fig = px.bar(comparison_data, x="Mes", y="Venta", text_auto="$.3s", color="Mes", color_discrete_sequence=["#20639b", "#9fbad0", "#43aa8b"])
        comparison_fig.update_layout(title="La misma regla para comparar meses", showlegend=False, height=360, yaxis_title="Dólares")
        comparison_col.plotly_chart(comparison_fig, width="stretch")

        st.subheader("5. ¿Quiénes ayudaron más?")
        top_client_col, top_product_col = st.columns(2)
        top_customers = pd.DataFrame(snapshot.get("top_customers", []))
        top_products = pd.DataFrame(snapshot.get("top_products", []))
        if not top_customers.empty:
            customer_fig = px.bar(top_customers.sort_values("value"), x="value", y="name", orientation="h", text_auto="$.3s", color_discrete_sequence=["#277da1"])
            customer_fig.update_layout(title="🏆 Clientes que más compraron", xaxis_title="Venta", yaxis_title="", height=350)
            top_client_col.plotly_chart(customer_fig, width="stretch")
        if not top_products.empty:
            product_fig = px.bar(top_products.sort_values("value"), x="value", y="name", orientation="h", text_auto="$.3s", color_discrete_sequence=["#43aa8b"])
            product_fig.update_layout(title="⭐ Productos que más vendieron", xaxis_title="Venta", yaxis_title="", height=350)
            top_product_col.plotly_chart(product_fig, width="stretch")

        st.subheader("6. Producto por producto: ¿qué cambió?")
        def complete_month_products(month_key, frozen_snapshot):
            """Use the most complete detailed source available for the month."""
            month_cut = st.session_state.profit_store.get("months", {}).get(month_key, {})
            candidates = []
            profit_invoices = month_cut.get("invoices", pd.DataFrame())
            if profit_invoices is not None and not profit_invoices.empty:
                candidates.append(("Rentabilidad", profit_invoices.copy()))
            if not active["invoices"].empty:
                candidates.append(("Facturas del corte comercial", active["invoices"].copy()))

            product_catalog = pd.concat(
                [frame[["code", "product"]] for frame in (forecast_df, stock_df)
                 if frame is not None and not frame.empty and {"code", "product"}.issubset(frame.columns)],
                ignore_index=True,
            ).drop_duplicates("code") if any(
                frame is not None and not frame.empty and {"code", "product"}.issubset(frame.columns)
                for frame in (forecast_df, stock_df)
            ) else pd.DataFrame(columns=["code", "product"])
            product_name_map = product_catalog.set_index("code")["product"].to_dict() if not product_catalog.empty else {}

            prepared = []
            for source_name, product_lines in candidates:
                if "date" not in product_lines or "code" not in product_lines:
                    continue
                product_lines["date"] = pd.to_datetime(product_lines["date"], errors="coerce")
                product_lines = product_lines[
                    product_lines["date"].dt.to_period("M") == pd.Period(month_key, freq="M")
                ].copy()
                if not product_lines.empty:
                    product_lines["code"] = product_lines["code"].map(profit_sku)
                    product_lines = product_lines[product_lines["code"].notna()].copy()
                    if "product" not in product_lines:
                        product_lines["product"] = product_lines["code"].map(product_name_map)
                    else:
                        product_lines["product"] = product_lines["product"].fillna(product_lines["code"].map(product_name_map))
                    product_lines["product"] = product_lines["product"].fillna(product_lines["code"])
                    product_lines["net_sales"] = pd.to_numeric(product_lines["net_sales"], errors="coerce").fillna(0)
                    product_lines["quantity"] = pd.to_numeric(product_lines.get("quantity", 0), errors="coerce").fillna(0)
                    grouped = product_lines.groupby("code", as_index=False).agg(
                        name=("product", "first"),
                        value=("net_sales", "sum"),
                        units=("quantity", "sum"),
                    )
                    prepared.append((grouped["code"].nunique(), len(product_lines), source_name, grouped))
            if prepared:
                return max(prepared, key=lambda item: (item[0], item[1]))[3]
            return pd.DataFrame((frozen_snapshot or {}).get("products", []))

        current_products = complete_month_products(selected_close_month, snapshot)
        previous_products = complete_month_products(previous_key, previous_snapshot)
        if previous_snapshot and not current_products.empty and not previous_products.empty:
            union_skus = len(set(previous_products["code"].astype(str)) | set(current_products["code"].astype(str)))
            coverage_cols = st.columns(3)
            coverage_cols[0].metric(f"SKU en {close_month_names[(period - 1).month]}", f"{previous_products['code'].nunique():,}")
            coverage_cols[1].metric(f"SKU en {close_month_names[period.month]}", f"{current_products['code'].nunique():,}")
            coverage_cols[2].metric("SKU distintos a comparar", f"{union_skus:,}")
            st.caption("Estos contadores muestran cuántos códigos fueron realmente reconocidos en las facturas detalladas de cada mes.")
            current_products = current_products.rename(columns={"name":"Producto actual", "value":"Venta actual", "units":"Unidades actuales"})
            previous_products = previous_products.rename(columns={"name":"Producto anterior", "value":"Venta anterior", "units":"Unidades anteriores"})
            product_comparison = previous_products.merge(current_products, on="code", how="outer")
            product_comparison["Producto"] = product_comparison["Producto actual"].fillna(product_comparison["Producto anterior"]).fillna(product_comparison["code"])
            for column in ["Venta anterior", "Venta actual", "Unidades anteriores", "Unidades actuales"]:
                product_comparison[column] = pd.to_numeric(product_comparison[column], errors="coerce").fillna(0)
            product_comparison["Diferencia $"] = product_comparison["Venta actual"] - product_comparison["Venta anterior"]
            product_comparison["Cambio %"] = (
                product_comparison["Diferencia $"] / product_comparison["Venta anterior"].replace(0, pd.NA)
            )

            def product_signal(row):
                if row["Venta anterior"] <= 0 and row["Venta actual"] > 0:
                    return "🆕 Nuevo"
                if row["Venta anterior"] > 0 and row["Venta actual"] <= 0:
                    return "⏸️ No se vendió"
                if pd.isna(row["Cambio %"]) or abs(row["Cambio %"]) <= .05:
                    return "🟡 Similar"
                return "🟢 Creció" if row["Cambio %"] > 0 else "🔴 Bajó"

            product_comparison["Señal"] = product_comparison.apply(product_signal, axis=1)
            compare_left, compare_right = st.columns([1, 2])
            compare_measure = compare_left.radio(
                "¿Qué quieres comparar?",
                ["Venta en dólares", "Unidades"],
                horizontal=True,
                key=f"close_product_measure_{selected_close_month}",
            )
            comparison_search = compare_right.text_input(
                "Buscar producto o código",
                key=f"close_product_search_{selected_close_month}",
            )
            visible_comparison = product_comparison.copy()
            if comparison_search:
                visible_comparison = visible_comparison[
                    visible_comparison["code"].astype(str).str.contains(comparison_search, case=False, na=False)
                    | visible_comparison["Producto"].astype(str).str.contains(comparison_search, case=False, na=False)
                ]

            previous_label = f"{close_month_names[(period - 1).month]} {(period - 1).year}"
            current_label = f"{close_month_names[period.month]} {period.year}"
            old_column, new_column = (
                ("Venta anterior", "Venta actual")
                if compare_measure == "Venta en dólares"
                else ("Unidades anteriores", "Unidades actuales")
            )
            ranked_products = visible_comparison.assign(
                Total=lambda frame: frame[[old_column, new_column]].max(axis=1)
            ).sort_values("Total", ascending=False)
            product_count = len(ranked_products)
            chart_products = ranked_products
            st.info(
                f"Mostrando los {product_count} productos reconocidos en septiembre u octubre. "
                "Desplácese dentro de la tabla para revisarlos todos."
            )
            selected_difference = "Diferencia $" if compare_measure == "Venta en dólares" else "Diferencia unidades"
            bar_products = chart_products[["code", "Producto", "Señal", old_column, new_column]].copy()
            bar_products[selected_difference] = bar_products[new_column] - bar_products[old_column]
            bar_products = bar_products.rename(columns={
                "code": "Código",
                old_column: previous_label,
                new_column: current_label,
            })
            bar_max = max(
                1.0,
                float(bar_products[[previous_label, current_label]].max().max()) if not bar_products.empty else 1.0,
            )
            value_format = "$%,.2f" if compare_measure == "Venta en dólares" else "%,.0f"
            difference_format = "$%,.2f" if compare_measure == "Venta en dólares" else "%+,.0f"
            st.markdown(f"#### 📊 {previous_label} frente a {current_label}")
            st.caption("Cada fila es un producto. Las dos barras usan la misma escala para que la comparación sea directa.")
            st.dataframe(
                bar_products,
                hide_index=True,
                width="stretch",
                height=760,
                column_config={
                    "Código": st.column_config.TextColumn(width="small"),
                    "Producto": st.column_config.TextColumn(width="large"),
                    "Señal": st.column_config.TextColumn(width="medium"),
                    previous_label: st.column_config.ProgressColumn(
                        previous_label, format=value_format, min_value=0, max_value=bar_max, width="medium"
                    ),
                    current_label: st.column_config.ProgressColumn(
                        current_label, format=value_format, min_value=0, max_value=bar_max, width="medium"
                    ),
                    selected_difference: st.column_config.NumberColumn(format=difference_format, width="small"),
                },
            )

            st.markdown("#### 📋 Tabla completa de productos")
            st.caption("Aquí aparecen todos los productos. Puede ordenar cualquier columna o ampliar la tabla con el botón de pantalla completa.")
            comparison_table = visible_comparison.sort_values("Diferencia $", ascending=False).rename(columns={"code":"Código"})[[
                "Código", "Producto", "Señal", "Unidades anteriores", "Unidades actuales",
                "Venta anterior", "Venta actual", "Diferencia $", "Cambio %",
            ]].copy()
            comparison_table["Cambio %"] = comparison_table["Cambio %"].map(
                lambda value: f"{value:+.1%}" if pd.notna(value) else "Nuevo"
            )
            st.dataframe(
                comparison_table,
                hide_index=True,
                width="stretch",
                height=min(820, 120 + 38 * len(comparison_table)),
                column_config={
                    "Código": st.column_config.TextColumn(width="small"),
                    "Producto": st.column_config.TextColumn(width="large"),
                    "Señal": st.column_config.TextColumn(width="medium"),
                    "Unidades anteriores": st.column_config.NumberColumn(format="%,.2f"),
                    "Unidades actuales": st.column_config.NumberColumn(format="%,.2f"),
                    "Venta anterior": st.column_config.NumberColumn(format="$%,.2f"),
                    "Venta actual": st.column_config.NumberColumn(format="$%,.2f"),
                    "Diferencia $": st.column_config.NumberColumn(format="$%,.2f"),
                },
            )
        elif previous_snapshot:
            st.info("El cierre anterior existe, pero todavía no tiene el detalle de productos. Se completará automáticamente desde Rentabilidad al actualizar la página.")
        else:
            st.info("Cuando exista el cierre del mes anterior, aquí aparecerá la comparación completa de cada producto.")

        st.subheader("7. Revisión antes de decir: “mes cerrado”")
        checks = [
            (abs(snapshot["billed"] - snapshot["credits"] - snapshot["net_sales"]) < .02, "Facturas menos notas de crédito es igual a la venta neta."),
            (abs(snapshot["national"] + snapshot["exports"] + snapshot["other"] - snapshot["net_sales"]) < .02, "Nacional + exportación + otras ventas coincide con la venta neta."),
            (snapshot.get("budget", 0) > 0, "El presupuesto del mes está cargado."),
            (snapshot.get("has_credit_classification", False), "Las notas de crédito pueden identificarse correctamente."),
            (snapshot.get("has_profitability", False), "Los costos están cargados para calcular la ganancia."),
            (snapshot.get("cost_coverage", 0) >= .999, "Todos los SKU vendidos tienen un costo válido."),
        ]
        check_columns = st.columns(2)
        for index, (passed, message) in enumerate(checks):
            if passed:
                check_columns[index % 2].success(f"✅ {message}")
            else:
                check_columns[index % 2].error(f"⚠️ {message}")

        passed_checks = sum(int(passed) for passed, _ in checks)
        if passed_checks == len(checks):
            st.success("🎉 Todo concilia. Este mes está listo para cerrarse.")
        else:
            st.warning(f"🔎 Pasamos {passed_checks} de {len(checks)} revisiones. Corrige las alertas antes del cierre definitivo.")

        st.subheader("8. La historia del mes en una frase")
        goal_text = "superamos la meta" if compliance is not None and compliance >= 1 else "quedamos cerca de la meta" if compliance is not None and compliance >= .9 else "quedamos por debajo de la meta" if compliance is not None else "todavía no cargamos la meta"
        growth_text = "vendimos más que el mes anterior" if month_growth is not None and month_growth >= 0 else "vendimos menos que el mes anterior" if month_growth is not None else "aún no tenemos un cierre anterior para comparar"
        margin_text = f"el margen fue {snapshot['margin']:.1%}" if snapshot.get("margin") is not None else "falta cargar los costos para conocer el margen"
        st.info(f"💡 En {close_month_names[period.month]} vendimos **{money(snapshot['net_sales'])}**, {goal_text}, {growth_text} y {margin_text}.")

with tab10:
    st.markdown(
        '<div class="close-title"><h2>🚚 Cierre de mes DISLUB</h2><p>Compare dos meses de DISLUB sin mezclar esta información con el cierre de ZICO.</p></div>',
        unsafe_allow_html=True,
    )
    st.info("Los archivos cargados aquí pertenecen únicamente a DISLUB. Los cierres y archivos de ZICO no se modifican.")

    def dislub_month_label(month_key):
        period_value = pd.Period(month_key, freq="M")
        return f"{close_month_names[period_value.month]} {period_value.year}"

    dislub_left, dislub_right = st.columns(2)
    with dislub_left:
        st.markdown("### 1️⃣ Mes anterior")
        st.caption("Ejemplo: septiembre. Cargue el archivo completo del mes.")
        dislub_previous_file = st.file_uploader(
            "Archivo DISLUB del mes anterior",
            type=["xlsx", "xls", "csv"],
            key=f"dislub_previous_{st.session_state.upload_generation}",
            help="Cargue el Excel o CSV exportado desde Asientos contables de Odoo.",
        )
        if dislub_previous_file:
            st.success(f"✅ Recibido: {dislub_previous_file.name}")
        dislub_previous_pdfs = st.file_uploader(
            "Facturas PDF del mes anterior",
            type="pdf",
            accept_multiple_files=True,
            key=f"dislub_previous_pdfs_{st.session_state.upload_generation}",
            help="Puede seleccionar varias facturas PDF al mismo tiempo.",
        )
        if dislub_previous_pdfs:
            st.success(f"✅ {len(dislub_previous_pdfs):,} PDF recibidos")

    with dislub_right:
        st.markdown("### 2️⃣ Mes actual")
        st.caption("Ejemplo: octubre. Cargue el archivo completo del mes.")
        dislub_current_file = st.file_uploader(
            "Archivo DISLUB del mes actual",
            type=["xlsx", "xls", "csv"],
            key=f"dislub_current_{st.session_state.upload_generation}",
            help="Cargue el Excel o CSV exportado desde Asientos contables de Odoo.",
        )
        if dislub_current_file:
            st.success(f"✅ Recibido: {dislub_current_file.name}")
        dislub_current_pdfs = st.file_uploader(
            "Facturas PDF del mes actual",
            type="pdf",
            accept_multiple_files=True,
            key=f"dislub_current_pdfs_{st.session_state.upload_generation}",
            help="Puede seleccionar varias facturas PDF al mismo tiempo.",
        )
        if dislub_current_pdfs:
            st.success(f"✅ {len(dislub_current_pdfs):,} PDF recibidos")

    if dislub_previous_file and dislub_current_file:
        try:
            dislub_cuts = [
                (dislub_previous_file.name, read_dislub_account_move(dislub_previous_file)),
                (dislub_current_file.name, read_dislub_account_move(dislub_current_file)),
            ]
            dislub_cuts.sort(key=lambda item: item[1]["month"])
            previous_name, previous_dislub = dislub_cuts[0]
            current_name, current_dislub = dislub_cuts[1]
            if previous_dislub["month"] == current_dislub["month"]:
                raise ValueError("Los dos archivos corresponden al mismo mes.")

            previous_dislub_label = dislub_month_label(previous_dislub["month"])
            current_dislub_label = dislub_month_label(current_dislub["month"])
            if previous_name != dislub_previous_file.name:
                st.warning(
                    f"Los archivos estaban en orden inverso. Los organicé automáticamente: "
                    f"{previous_dislub_label} primero y {current_dislub_label} después."
                )
            else:
                st.success(f"Meses validados: {previous_dislub_label} y {current_dislub_label}.")

            dislub_difference = current_dislub["net_sales"] - previous_dislub["net_sales"]
            dislub_growth = (
                current_dislub["net_sales"] / previous_dislub["net_sales"] - 1
                if previous_dislub["net_sales"] else None
            )
            st.markdown("### 1. Resultado comercial")
            dislub_metrics = st.columns(4)
            dislub_metrics[0].metric(previous_dislub_label, f"${previous_dislub['net_sales']:,.2f}")
            dislub_metrics[1].metric(current_dislub_label, f"${current_dislub['net_sales']:,.2f}")
            dislub_metrics[2].metric("Diferencia", f"${dislub_difference:,.2f}")
            dislub_metrics[3].metric(
                "Crecimiento",
                f"{dislub_growth:+.1%}" if dislub_growth is not None else "Sin base",
            )

            st.markdown("### 2. Revisión de los archivos")
            validation_cols = st.columns(4)
            validation_cols[0].metric("Facturas publicadas anteriores", f"{previous_dislub['published']:,}")
            validation_cols[1].metric("Facturas publicadas actuales", f"{current_dislub['published']:,}")
            validation_cols[2].metric("Canceladas anteriores", f"{previous_dislub['cancelled']:,}")
            validation_cols[3].metric("Canceladas actuales", f"{current_dislub['cancelled']:,}")

            st.markdown("### 3. Comparación por cliente")
            dislub_clients = previous_dislub["clients"].rename(columns={"Venta": previous_dislub_label}).merge(
                current_dislub["clients"].rename(columns={"Venta": current_dislub_label}),
                on="Cliente",
                how="outer",
            ).fillna(0)
            dislub_clients["Diferencia"] = dislub_clients[current_dislub_label] - dislub_clients[previous_dislub_label]
            dislub_clients["Cambio %"] = (
                dislub_clients["Diferencia"] / dislub_clients[previous_dislub_label].replace(0, pd.NA)
            )

            def dislub_signal(row):
                if row[previous_dislub_label] <= 0 and row[current_dislub_label] > 0:
                    return "🆕 Nuevo"
                if row[previous_dislub_label] > 0 and row[current_dislub_label] <= 0:
                    return "⏸️ Sin venta"
                if abs(row["Diferencia"]) < .01:
                    return "🟡 Igual"
                return "🟢 Creció" if row["Diferencia"] > 0 else "🔴 Bajó"

            dislub_clients["Señal"] = dislub_clients.apply(dislub_signal, axis=1)
            dislub_clients = dislub_clients.sort_values(current_dislub_label, ascending=False)
            client_bar_max = max(
                1.0,
                float(dislub_clients[[previous_dislub_label, current_dislub_label]].max().max()),
            )
            st.dataframe(
                dislub_clients[["Cliente", "Señal", previous_dislub_label, current_dislub_label, "Diferencia", "Cambio %"]],
                hide_index=True,
                width="stretch",
                height=min(650, 110 + 38 * len(dislub_clients)),
                column_config={
                    "Cliente": st.column_config.TextColumn(width="large"),
                    "Señal": st.column_config.TextColumn(width="medium"),
                    previous_dislub_label: st.column_config.ProgressColumn(
                        format="$%,.2f", min_value=0, max_value=client_bar_max, width="medium"
                    ),
                    current_dislub_label: st.column_config.ProgressColumn(
                        format="$%,.2f", min_value=0, max_value=client_bar_max, width="medium"
                    ),
                    "Diferencia": st.column_config.NumberColumn(format="$%,.2f"),
                    "Cambio %": st.column_config.NumberColumn(format="%.1%%"),
                },
            )
            st.info(
                "Estos archivos de Asientos contables contienen facturas y clientes, pero no incluyen líneas de producto. "
                "Para comparar unidades y SKU de DISLUB necesitaremos el reporte detallado de líneas de factura."
            )
        except Exception as exc:
            st.error(f"No pude construir el cierre de DISLUB: {exc}")
    else:
        st.warning("Cargue los dos archivos para comenzar la comparación mensual de DISLUB.")

    st.divider()
    st.markdown("### 4. Comparación de productos desde las facturas PDF")
    if dislub_previous_pdfs and dislub_current_pdfs:
        try:
            dislub_pdf_cuts = []
            for source_label, pdf_files in [
                ("recuadro izquierdo", dislub_previous_pdfs),
                ("recuadro derecho", dislub_current_pdfs),
            ]:
                pdf_lines = read_profitability_pdfs(pdf_files)
                if pdf_lines.empty:
                    raise ValueError(f"No pude leer líneas de productos en el {source_label}.")
                pdf_lines["date"] = pd.to_datetime(pdf_lines["date"], errors="coerce")
                pdf_months = sorted(pdf_lines["date"].dropna().dt.to_period("M").astype(str).unique())
                if len(pdf_months) != 1:
                    raise ValueError(
                        f"Las facturas del {source_label} deben pertenecer a un solo mes. "
                        f"Se encontraron: {', '.join(pdf_months) or 'sin fecha'}"
                    )
                dislub_pdf_cuts.append((pdf_months[0], source_label, pdf_lines))

            dislub_pdf_cuts.sort(key=lambda item: item[0])
            previous_pdf_month, previous_pdf_source, previous_pdf_lines = dislub_pdf_cuts[0]
            current_pdf_month, current_pdf_source, current_pdf_lines = dislub_pdf_cuts[1]
            if previous_pdf_month == current_pdf_month:
                raise ValueError("Los dos grupos de PDF corresponden al mismo mes.")

            previous_pdf_label = dislub_month_label(previous_pdf_month)
            current_pdf_label = dislub_month_label(current_pdf_month)
            if previous_pdf_source != "recuadro izquierdo":
                st.warning(
                    f"Los PDF estaban en orden inverso. Los organicé automáticamente: "
                    f"{previous_pdf_label} primero y {current_pdf_label} después."
                )

            def dislub_pdf_products(lines, value_name, unit_name):
                def longest_product_name(values):
                    names = [str(value).strip() for value in values.dropna() if str(value).strip()]
                    if not names:
                        return "Producto sin descripción"
                    # The invoice often repeats the SKU in brackets before the
                    # description. The code already has its own visible column.
                    cleaned = [re.sub(r"^\s*\[[^\]]+\]\s*", "", name).strip() for name in names]
                    return max(cleaned, key=len)

                if "barcode" not in lines:
                    lines = lines.assign(barcode="")
                result = lines.groupby("code", as_index=False).agg(
                    Producto=("product", longest_product_name),
                    EAN=("barcode", lambda values: next((str(value) for value in values if str(value).strip()), "")),
                    **{value_name: ("net_sales", "sum"), unit_name: ("quantity", "sum")},
                )
                def identify_brand(row):
                    product_key = _plain_header(row["Producto"])
                    code_key = str(row["code"] or "")
                    ean_key = str(row["EAN"] or "")
                    if "el pino" in product_key:
                        return "El Pino"
                    if "artesanal" in product_key or ean_key.startswith("786122383") or code_key.startswith(("0103", "0203")):
                        return "El Artesanal"
                    if "karay" in product_key or ean_key.startswith("786212351"):
                        return "El Pino"
                    return "Marca no identificada"

                result["Marca"] = result.apply(identify_brand, axis=1)
                result["Producto"] = result.apply(
                    lambda row: (
                        f"{row['Marca']} · {row['Producto']} · EAN {row['EAN']}"
                        if row["EAN"] else f"{row['Marca']} · {row['Producto']}"
                    ),
                    axis=1,
                )
                return result.drop(columns="EAN")

            previous_pdf_products = dislub_pdf_products(
                previous_pdf_lines, f"Venta {previous_pdf_label}", f"Unidades {previous_pdf_label}"
            )
            current_pdf_products = dislub_pdf_products(
                current_pdf_lines, f"Venta {current_pdf_label}", f"Unidades {current_pdf_label}"
            )
            dislub_product_comparison = previous_pdf_products.merge(
                current_pdf_products,
                on="code",
                how="outer",
                suffixes=(" anterior", " actual"),
            )
            dislub_product_comparison["Nombre completo del producto"] = dislub_product_comparison.apply(
                lambda row: max(
                    [
                        str(value).strip()
                        for value in [row.get("Producto anterior"), row.get("Producto actual")]
                        if pd.notna(value) and str(value).strip()
                    ] or [str(row.get("code", "Producto sin descripción"))],
                    key=len,
                ),
                axis=1,
            )
            dislub_product_comparison["Marca"] = dislub_product_comparison["Marca actual"].fillna(
                dislub_product_comparison["Marca anterior"]
            ).fillna("Marca no identificada")
            previous_sale_col = f"Venta {previous_pdf_label}"
            current_sale_col = f"Venta {current_pdf_label}"
            previous_units_col = f"Unidades {previous_pdf_label}"
            current_units_col = f"Unidades {current_pdf_label}"
            for column in [previous_sale_col, current_sale_col, previous_units_col, current_units_col]:
                dislub_product_comparison[column] = pd.to_numeric(
                    dislub_product_comparison[column], errors="coerce"
                ).fillna(0)
            dislub_product_comparison["Diferencia $"] = (
                dislub_product_comparison[current_sale_col] - dislub_product_comparison[previous_sale_col]
            )
            dislub_product_comparison["Cambio %"] = (
                dislub_product_comparison["Diferencia $"]
                / dislub_product_comparison[previous_sale_col].replace(0, pd.NA)
            )

            def dislub_product_signal(row):
                if row[previous_sale_col] <= 0 and row[current_sale_col] > 0:
                    return "🆕 Nuevo"
                if row[previous_sale_col] > 0 and row[current_sale_col] <= 0:
                    return "⏸️ Sin venta"
                if abs(row["Diferencia $"]) < .01:
                    return "🟡 Igual"
                return "🟢 Creció" if row["Diferencia $"] > 0 else "🔴 Bajó"

            dislub_product_comparison["Señal"] = dislub_product_comparison.apply(dislub_product_signal, axis=1)
            dislub_product_comparison = dislub_product_comparison.sort_values(current_sale_col, ascending=False)
            dislub_product_metrics = st.columns(3)
            dislub_product_metrics[0].metric("SKU del mes anterior", f"{previous_pdf_products['code'].nunique():,}")
            dislub_product_metrics[1].metric("SKU del mes actual", f"{current_pdf_products['code'].nunique():,}")
            dislub_product_metrics[2].metric("SKU distintos", f"{dislub_product_comparison['code'].nunique():,}")

            dislub_product_measure = st.radio(
                "Comparar productos por",
                ["Venta en dólares", "Unidades"],
                horizontal=True,
                key="dislub_product_measure",
            )
            if dislub_product_measure == "Venta en dólares":
                old_bar_col, new_bar_col = previous_sale_col, current_sale_col
                difference_col = "Diferencia $"
                dislub_bar_format = "$%,.2f"
            else:
                old_bar_col, new_bar_col = previous_units_col, current_units_col
                difference_col = "Diferencia unidades"
                dislub_product_comparison[difference_col] = (
                    dislub_product_comparison[current_units_col] - dislub_product_comparison[previous_units_col]
                )
                dislub_bar_format = "%,.0f"
            dislub_product_max = max(
                1.0,
                float(dislub_product_comparison[[old_bar_col, new_bar_col]].max().max()),
            )
            st.dataframe(
                dislub_product_comparison[[
                    "code", "Marca", "Nombre completo del producto", "Señal",
                    old_bar_col, new_bar_col, difference_col, "Cambio %"
                ]].rename(columns={"code": "Código"}),
                hide_index=True,
                width="stretch",
                height=760,
                column_config={
                    "Código": st.column_config.TextColumn(width="small"),
                    "Marca": st.column_config.TextColumn(width="medium"),
                    "Nombre completo del producto": st.column_config.TextColumn(width="large"),
                    "Señal": st.column_config.TextColumn(width="medium"),
                    old_bar_col: st.column_config.ProgressColumn(
                        format=dislub_bar_format, min_value=0, max_value=dislub_product_max, width="medium"
                    ),
                    new_bar_col: st.column_config.ProgressColumn(
                        format=dislub_bar_format, min_value=0, max_value=dislub_product_max, width="medium"
                    ),
                    difference_col: st.column_config.NumberColumn(
                        format="$%,.2f" if dislub_product_measure == "Venta en dólares" else "%+,.0f"
                    ),
                    "Cambio %": st.column_config.NumberColumn(format="%.1%%"),
                },
            )
        except Exception as exc:
            st.error(f"No pude comparar los productos de los PDF: {exc}")
    elif dislub_previous_pdfs or dislub_current_pdfs:
        st.warning("Falta cargar las facturas PDF del otro mes.")
    else:
        st.info("Cargue las facturas PDF de ambos meses para comparar productos y unidades.")

st.caption("Regla: el stock usa Cantidad disponible. Va lento si el avance está más de 10 puntos por debajo del tiempo transcurrido; va más rápido si está más de 10 puntos por encima.")
