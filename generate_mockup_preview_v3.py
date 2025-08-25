# -*- coding: utf-8 -*-
"""
generate_mockup_preview_v3.py

- خروجی تایم‌استمپ‌دار + کپی به latest و انکدینگ utf-8-sig
- سرعت: Parquet-first برای متادیتا
- category_paths: مسیرهای آیدی، با منطق سلسله‌مراتبی سخت‌گیرانه
- فایل جانبی category_paths_verbose.csv (نام + ID)
- فقط از «عنوان (انگلیسی) ترمیم شده» برای product_name_en
- استفاده از categories_tshirt_lookup.pkl در مسیرهای استاندارد (اگر موجود)
"""

import os, re, json, shutil, argparse, pickle
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np

# ----------------- ENV / SKU --------------------------------------------------
try:
    from dotenv import load_dotenv  # optional
except ImportError:
    load_dotenv = None

ROOT_DEFAULT = Path(os.environ.get("IMMAGE_HOME", Path.cwd())).resolve()
ENV_PATH = ROOT_DEFAULT / "config" / ".env"
if load_dotenv:
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=str(ENV_PATH))
    else:
        load_dotenv()
else:
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

from sku_codec import encode_sku  # scripts/sku_codec.py

# ----------------- Helpers ----------------------------------------------------
def ts_now() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M")

def norm_colname(s: str) -> str:
    s = str(s).replace("\u200c", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def is_seq(v): return isinstance(v, (list, tuple, np.ndarray, pd.Series))

def safe_val(x):
    if is_seq(x):
        out = []
        for it in list(x):
            if is_seq(it):
                s = safe_val(it)
                if s: out.append(s)
            else:
                if it is None: continue
                try:
                    if pd.isna(it): continue
                except Exception:
                    pass
                out.append(str(it))
        return ", ".join([s for s in out if s != ""])
    if x is None: return ""
    try:
        if pd.isna(x): return ""
    except Exception:
        pass
    return str(x)

def strip_parens(txt: str) -> str:
    if not txt: return ""
    return re.sub(r"\s*\(.*?\)\s*", "", str(txt)).strip()

def detect_color_from_suffix(filename: str) -> str:
    low = filename.lower()
    if low.endswith(("arttshirtb.jpg", "arttshirtb.jpeg", "arttshirtb.png")):
        return "مشکی"
    if low.endswith(("arttshirtw.jpg", "arttshirtw.jpeg", "arttshirtw.png")):
        return "سفید"
    return ""

def explode_multi(val: str):
    if not val: return []
    parts = re.split(r"\s*\|\s*|\s*،\s*|\s*,\s*", str(val))
    return [p for p in (t.strip() for t in parts) if p]

def normalize_meta_term_fa(t: str) -> str:
    t = strip_parens(t or "").strip()
    if t == "مردم":
        t = "اشخاص"
    # حذف «دکور» و «دکوراسیون» به‌صورت واژهٔ مستقل
    t = re.sub(r'(^|\s)(?:دکوراسیون|دکور)(?=\s|$)', " ", t)
    t = re.sub(r'\s+', ' ', t).strip()
    return t

def clean_en_title_once(title: str) -> str:
    """رفع تکرارهایی شبیه:  "A", A  یا  A, A  یا دوبل‌کوتیشن‌های اضافه."""
    t = (title or "").strip()
    if not t:
        return t
    # ""A", A  ->  "A"
    m = re.match(r'^\s*"?([^"]+?)"?\s*,\s*\1\s*$', t)
    if m:
        return f'{m.group(1)}'
    # A, A -> A
    m2 = re.match(r'^\s*(.+?)\s*,\s*\1\s*$', t)
    if m2:
        return m2.group(1)
    # جمع کردن کوتیشن‌های دوتایی
    t = t.replace('""', '"').strip()
    return t

# ----------------- IO: Excel / Parquet ---------------------------------------
def load_meta_any(excel_path: Path) -> pd.DataFrame:
    pq = excel_path.with_suffix(".parquet")
    if pq.exists():
        # Parquet-first برای سرعت
        return pd.read_parquet(pq, engine="pyarrow")
    return pd.read_excel(excel_path, header=0, dtype=str, engine="openpyxl")

def load_excel(excel_path: Path) -> pd.DataFrame:
    df = load_meta_any(excel_path)
    df.columns = [norm_colname(c) for c in df.columns]

    rename = {}
    for col in df.columns:
        raw = str(col); c = norm_colname(raw); lc = c.lower()

        # code
        if ("کد تصویر" in c and "کد محصول" in c) or "product code" in lc or lc == "code":
            rename[raw] = "code"; continue

        # عنوان‌ها
        if ("عنوان (فارسی)" in c) or ("title (fa)" in lc):
            rename[raw] = "product_name_fa"; continue

        # فقط «عنوان (انگلیسی) ترمیم شده» → product_name_en
        if (("عنوان (انگلیسی)" in c) and ("ترمیم" in c)) or ("title (en) fixed" in lc):
            rename[raw] = "product_name_en"; continue

        # اگر «عنوان (انگلیسی)» ساده بود، فقط اگر هنوز product_name_en ست نشده:
        if (("عنوان (انگلیسی)" in c) or ("title (en)" in lc)) and ("ترمیم" not in c):
            rename.setdefault(raw, "product_name_en")
            continue

        # alt raw (اختیاری)
        if ("ALT" in raw) or ("alt" in lc) or ("متن جایگزین" in c):
            rename[raw] = "alt_fa_src"; continue

        # دسته/موضوع/سبک/کلیدواژه
        if "دسته" in c or "category" in lc:
            if "فارسی" in c or "(fa)" in lc: rename[raw] = "categories_fa"
            elif "انگلیسی" in c or "(en)" in lc: rename[raw] = "categories_en"
            else: rename[raw] = "categories_en"
            continue
        if "موضوع" in c:
            if "فارسی" in c or "(fa)" in lc: rename[raw] = "subject_fa"; continue
            if "انگلیسی" in c or "(en)" in lc: rename[raw] = "subject_en"; continue
        if "سبک هنری" in c:
            if "فارسی" in c or "(fa)" in lc: rename[raw] = "style_fa"; continue
            if "انگلیسی" in c or "(en)" in lc: rename[raw] = "style_en"; continue
        if "کلیدواژه" in c or "keywords" in lc:
            if "فارسی" in c or "(fa)" in lc: rename[raw] = "tags_fa_raw"; continue
            if "انگلیسی" in c or "(en)" in lc: rename[raw] = "tags_en_raw"; continue

        # هنرمند
        if "هنرمند" in c and "سبک مشابه" not in c:
            if "فارسی" in c: rename[raw] = "artist_fa"; continue
            if "انگلیسی" in c: rename[raw] = "artist_en"; continue

    if rename:
        df = df.rename(columns=rename)

    # code
    if "code" not in df.columns:
        for col in df.columns:
            if isinstance(col, str) and ("کد تصویر" in col) and ("کد محصول" in col):
                df["code"] = df[col].apply(lambda x: x.split("|")[1].strip() if isinstance(x, str) and "|" in x else str(x).strip())
                break
    if "code" not in df.columns:
        raise KeyError("Column 'code' not found after normalization.")

    # fallback product_name_en اگر fixed نبود
    if "product_name_en" not in df.columns:
        for col in df.columns:
            if "عنوان (انگلیسی)" in str(col) or "title (en)" in str(col).lower():
                df["product_name_en"] = df[col].astype(str)
                break

    df["code"] = df["code"].astype(str)
    return df

# ----------------- Categories loading / indexing ------------------------------
def _norm_en_token(s: str) -> str:
    if s is None: return ""
    s = str(s)
    s = s.replace("\u2010", "-").replace("\u2011", "-").replace("\u2012", "-").replace("\u2013", "-").replace("\u2014", "-")
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()

def _extract_en_tail(name: str) -> str:
    """استخراج واژهٔ انگلیسی داخل آخرین پرانتز نام دسته."""
    if not name: return ""
    m = re.search(r"\(([^()]+)\)\s*$", str(name))
    return m.group(1) if m else ""

def load_categories_catalog(root: Path):
    candidates = [
        root / "data" / "manifests" / "categories_tshirt_lookup.pkl",
        root / "data" / "exports" / "categories" / "tshirts" / "latest" / "categories_tshirt_lookup.pkl",
        root / "data" / "exports" / "categories" / "tshirts" / "latest" / "tshirt_categories.json",
        root / "data" / "manifests" / "tshirt_categories.json",
    ]
    for p in candidates:
        if p.exists():
            if p.suffix == ".pkl":
                with open(p, "rb") as f:
                    obj = pickle.load(f)
                if isinstance(obj, dict) and "cats" in obj:
                    cats = obj["cats"]
                elif isinstance(obj, list):
                    cats = obj
                else:
                    for k in ("categories", "data"):
                        if isinstance(obj, dict) and k in obj:
                            cats = obj[k]; break
                    else:
                        raise ValueError("Unsupported pickle structure for categories.")
                return cats
            else:
                with open(p, "r", encoding="utf-8") as f:
                    cats = json.load(f)
                return cats
    raise FileNotFoundError("Category definitions not found in expected locations.")

def build_category_indexes(cats):
    by_id = {}
    parent_of = {}
    en_tail_by_id = {}
    en_to_ids = {}
    for c in cats:
        cid = c["id"]
        by_id[cid] = c
        parent_of[cid] = c.get("parent")
        en_tail = _extract_en_tail(c.get("name", ""))
        key = _norm_en_token(en_tail)
        en_tail_by_id[cid] = key
        if key:
            en_to_ids.setdefault(key, set()).add(cid)

    chain_cache = {}
    def chain(cid):
        if cid in chain_cache:
            return chain_cache[cid]
        cur = cid
        path = []
        while cur is not None:
            path.append(cur)
            cur = parent_of.get(cur)
        chain_cache[cid] = list(reversed(path))
        return chain_cache[cid]

    return by_id, parent_of, en_tail_by_id, en_to_ids, chain_cache

# ----------------- Core: build base rows (مثل v2) ----------------------------
def build_output_base(df_meta: pd.DataFrame, mockups_dir: Path) -> pd.DataFrame:
    images = [p for p in mockups_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]

    prod = {}  # code -> {images, colors, main}
    for img in images:
        filename = img.name
        base = filename.rsplit(".", 1)[0]
        parts = base.split(" ", 1)
        code_from_name = parts[0]
        color = detect_color_from_suffix(filename)

        d = prod.setdefault(code_from_name, {"images": [], "colors": set(), "main": None})
        d["images"].append(filename)
        if color:
            d["colors"].add(color)
        if d["main"] is None or filename < d["main"]:
            d["main"] = filename

    meta_by_code = df_meta.set_index("code") if "code" in df_meta.columns else pd.DataFrame()

    rows = []
    for code, data in sorted(prod.items(), key=lambda x: x[0]):
        if not meta_by_code.empty and code in meta_by_code.index:
            meta = meta_by_code.loc[[code]]
        else:
            meta = pd.DataFrame(columns=df_meta.columns)

        title_fa = safe_val(meta["product_name_fa"].values[0] if ("product_name_fa" in meta.columns and not meta.empty) else "")
        title_en_fixed = clean_en_title_once(safe_val(meta["product_name_en"].values[0] if ("product_name_en" in meta.columns and not meta.empty) else ""))
        artist_fa = safe_val(meta["artist_fa"].values[0] if ("artist_fa" in meta.columns and not meta.empty) else "")
        artist_en = safe_val(meta["artist_en"].values[0] if ("artist_en" in meta.columns and not meta.empty) else "")
        artist_fa_clean = strip_parens(artist_fa)

        categories_fa = safe_val(meta["categories_fa"].values[0] if ("categories_fa" in meta.columns and not meta.empty) else "")
        subject_fa    = safe_val(meta["subject_fa"].values[0]    if ("subject_fa"    in meta.columns and not meta.empty) else "")
        style_fa      = safe_val(meta["style_fa"].values[0]      if ("style_fa"      in meta.columns and not meta.empty) else "")
        tags_fa_raw   = safe_val(meta["tags_fa_raw"].values[0]   if ("tags_fa_raw"   in meta.columns and not meta.empty) else "")

        sku_encoded = encode_sku(str(code))

        # product_name_fa
        product_name_fa = f"تیشرت طرح‌دار {strip_parens(title_fa)}".strip()
        if artist_fa_clean:
            product_name_fa += f" اثر {artist_fa_clean}"
        product_name_fa += f" ({sku_encoded})"

        # product_name_en (فقط fixed)
        product_name_en = f'Graphic T-Shirt "{title_en_fixed}"'.strip()
        if artist_en:
            product_name_en += f" by {artist_en}"

        # colors
        colors = list(data["colors"])
        ordered = []
        if "سفید" in colors: ordered.append("سفید")
        if "مشکی" in colors: ordered.append("مشکی")
        for c in sorted(colors):
            if c not in ordered:
                ordered.append(c)
        color_str = "، ".join(ordered) if ordered else ""

        # tags_fa
        tags = []
        tags.append("تیشرت طرح‌دار")
        if "مشکی" in colors: tags.append("تیشرت مشکی طرح دار")
        if "سفید" in colors: tags.append("تیشرت سفید طرح دار")
        # meta-derived tags fa
        meta_tags = explode_multi(categories_fa) + explode_multi(subject_fa) + explode_multi(style_fa) + explode_multi(tags_fa_raw)
        clean_meta, seen = [], set()
        for t in meta_tags:
            t2 = normalize_meta_term_fa(t)
            if t2 and t2 not in seen:
                seen.add(t2); clean_meta.append(t2)
        for t in clean_meta:
            tags.append(f"تیشرت با طرح {t}")
        tags.append(f"تیشرت طرح دار آثار {artist_fa_clean or 'ناشناس'}")
        tags_fa = " | ".join(tags)

        # alt_fa
        style_main = strip_parens(style_fa).split(",")[0].split("|")[0].split("،")[0].strip() if style_fa else ""
        alt_core = f"تیشرت طرح‌دار {strip_parens(title_fa)}"
        if style_main:
            alt_core += f"، {style_main}"
        if artist_fa_clean:
            alt_core += f" اثر {artist_fa_clean}"
        main_image = data["main"] or (min(data["images"]) if data["images"] else "")
        if len(alt_core) > 90:
            alt_fa = f"تیشرت طرح‌دار آثار {artist_fa_clean or 'ناشناس'} - immage.ir"
        else:
            alt_fa = f"{alt_core} | فروشگاه ایماژ"

        rows.append({
            "mockup_file": main_image,
            "color": color_str,
            "code": str(code),
            "sku": str(code),
            "product_name_fa": product_name_fa,
            "product_name_en": product_name_en,
            "categories_suggested": "",
            "tags_fa": tags_fa,
            "alt_fa": alt_fa,
            "sku_encoded": sku_encoded
        })

    return pd.DataFrame(rows)

# ----------------- Category assignment (hierarchical AND) ---------------------
def collect_en_terms_for_code(df_meta: pd.DataFrame, code: str) -> set:
    if "code" not in df_meta.columns: return set()
    meta_by_code = df_meta.set_index("code")
    if code not in meta_by_code.index: return set()
    row = meta_by_code.loc[code]
    terms = set()
    for col in ["categories_en", "subject_en", "style_en", "tags_en_raw"]:
        if col in row:
            val = safe_val(row[col])
            for t in explode_multi(val):
                key = _norm_en_token(t.strip().strip('"').strip("'"))
                if key:
                    terms.add(key)
    return terms

def compute_category_paths(df_out: pd.DataFrame, df_meta: pd.DataFrame, cats):
    """
    منطق: 63 و 65 برای همه هستند (بدون شرط). بعد از 65، برای ورود به هر سطح
    باید «واژه ENِ خود آن سطح» در متادیتا باشد؛ برای سطح n>2 همچنین
    تمام واژه‌های EN سطوح قبلی (پدر و پدربزرگ‌ها) هم باید باشند.
    """
    by_id, parent_of, en_tail_by_id, en_to_ids, chain_cache = build_category_indexes(cats)

    # آیدی‌های ویژه‌ی ریشه‌ها
    ROOT_T = 63
    CAT_ROOT = 65

    def ids_path_str(path_ids: list[int]) -> str:
        return "/".join(str(i) for i in path_ids)

    def verbose_path_str(path_ids: list[int]) -> str:
        parts = []
        for i in path_ids:
            node = by_id.get(i)
            parts.append(f"{node['name']} ({i})" if node else f"(unknown {i})")
        return " / ".join(parts)

    category_paths_ids = []
    uncategorized_idx = []
    code_to_verbose = {}

    # پیش‌محاسبه: مسیر کامل هر دسته
    def get_chain(cid: int) -> list[int]:
        if cid in chain_cache:
            return chain_cache[cid]
        cur = cid
        path = []
        while cur is not None:
            path.append(cur)
            cur = parent_of.get(cur)
        path_ids = list(reversed(path))
        chain_cache[cid] = path_ids
        return path_ids

    for idx, row in df_out.iterrows():
        code = row["code"]
        en_terms = collect_en_terms_for_code(df_meta, code)

        # پایه: همه محصولات حداقل 63/65 را می‌گیرند
        paths = { (ROOT_T, CAT_ROOT) }

        # نامزدها: همه‌ی دسته‌هایی که EN-tailشان در متادیتاست
        matched_ids = set()
        for en_key, ids in en_to_ids.items():
            if en_key and en_key in en_terms:
                matched_ids.update(ids)

        for cid in matched_ids:
            chain_ids = get_chain(cid)
            # باید زنجیره حداقل [63,65,...] باشد؛ اگر نبود، نادیده بگیر
            try:
                i63 = chain_ids.index(ROOT_T)
                i65 = chain_ids.index(CAT_ROOT)
                assert i65 == i63 + 1
            except Exception:
                continue

            # از بعدِ 65 به بعد، «AND» روی واژه‌های EN
            # یعنی تا هرجایی که واژه‌ی EN همان سطح وجود دارد، ادامه بده؛
            # اگر اولین سطح بعد از 65 هم موجود نبود، هیچ عمقی اضافه نمی‌شود.
            valid_end = i65  # فعلاً فقط تا 65
            for j in range(i65 + 1, len(chain_ids)):
                tail = en_tail_by_id.get(chain_ids[j], "")
                if tail and tail in en_terms:
                    valid_end = j
                else:
                    break

            if valid_end > i65:
                paths.add(tuple(chain_ids[:valid_end + 1]))

        # ساخت خروجی رشته‌ای
        id_strings = sorted(ids_path_str(list(t)) for t in paths)
        category_paths_ids.append(" | ".join(id_strings))

        # verbose
        verbose_strings = sorted(verbose_path_str(list(t)) for t in paths)
        code_to_verbose[code] = " | ".join(verbose_strings)

        # اگر فقط 63/65 باشد (هیچ زیرشاخه‌ای نرفته)، آن را «بدون متادیتا» حساب کنیم
        if paths == { (ROOT_T, CAT_ROOT) }:
            uncategorized_idx.append(idx)

    return category_paths_ids, uncategorized_idx, code_to_verbose

# ----------------- Save outputs -----------------------------------------------
def save_outputs(df_out: pd.DataFrame, root: Path):
    base_out = root / r"data\exports\previews\mockup_test"
    run_dir = base_out / ts_now()
    latest_dir = base_out / "latest"
    run_dir.mkdir(parents=True, exist_ok=True)
    latest_dir.mkdir(parents=True, exist_ok=True)

    out_csv = run_dir / "mockup_preview.csv"
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")

    manifest = {
        "run_at": datetime.now().replace(microsecond=0).isoformat(),
        "count": int(df_out.shape[0]),
        "outputs": {
            "csv": str(out_csv),
            "run_dir": str(run_dir),
            "latest_dir": str(latest_dir)
        }
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # refresh latest
    for p in latest_dir.glob("*"):
        if p.is_file(): p.unlink()
    shutil.copy2(out_csv, latest_dir / "mockup_preview.csv")
    shutil.copy2(run_dir / "manifest.json", latest_dir / "manifest.json")

    print("✅ Preview generated.")
    print(f"→ پوشه‌ی اجرا: {run_dir}")
    print(f"→ آخرین خروجی: {latest_dir}")
    return run_dir, latest_dir

# ----------------- Main -------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Generate mockup preview CSV (v3) with hierarchical category paths + verbose file.")
    parser.add_argument("--excel", "-e", required=True, help="e.g. data\\sources\\images_meta\\Image_metadata_translation.xlsx")
    parser.add_argument("--mockups", "-m", required=True, help="e.g. data\\sources\\mockups\\tshirts")
    parser.add_argument("--root", "-r", default=str(ROOT_DEFAULT), help="Project root (default: CWD or IMMAGE_HOME)")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    excel_path = (root / args.excel).resolve() if not str(args.excel).startswith(str(root)) else Path(args.excel)
    mockups_dir = (root / args.mockups).resolve() if not str(args.mockups).startswith(str(root)) else Path(args.mockups)

    if not excel_path.exists():
        raise FileNotFoundError(f"Excel not found: {excel_path}")
    if not mockups_dir.exists():
        raise FileNotFoundError(f"Mockups dir not found: {mockups_dir}")

    # متادیتا و خروجی پایه
    df_meta = load_excel(excel_path)
    df_out = build_output_base(df_meta, mockups_dir)

    # دسته‌ها
    cats = load_categories_catalog(root)

    # محاسبه مسیرها با منطق AND سلسله‌مراتبی
    category_paths_ids, uncat_idx, code_to_verbose = compute_category_paths(df_out, df_meta, cats)
    df_out["category_paths"] = category_paths_ids  # ستون اصلی در خروجی

    # ذخیره خروجی اصلی
    run_dir, latest_dir = save_outputs(df_out, root)

    # فایل جانبی verbose
    verbose_rows = [{"code": code, "category_paths_verbose": path} for code, path in code_to_verbose.items()]
    df_verbose = pd.DataFrame(verbose_rows).sort_values("code")
    verbose_csv = run_dir / "category_paths_verbose.csv"
    df_verbose.to_csv(verbose_csv, index=False, encoding="utf-8-sig")
    try:
        shutil.copy2(verbose_csv, latest_dir / "category_paths_verbose.csv")
    except Exception:
        pass

    # محصولات بدون متادیتا (فقط 63/65)
    if uncat_idx:
        df_uncat = df_out.loc[uncat_idx, ["code", "product_name_fa", "product_name_en", "category_paths"]]
        uncat_file = run_dir / "uncategorized_products.csv"
        df_uncat.to_csv(uncat_file, index=False, encoding="utf-8-sig")
        try:
            shutil.copy2(uncat_file, latest_dir / "uncategorized_products.csv")
        except Exception:
            pass

if __name__ == "__main__":
    main()
