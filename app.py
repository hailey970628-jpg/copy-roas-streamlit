import streamlit as st

# ✅ 스트림릿에서 가장 먼저 호출되어야 하는 부분
st.set_page_config(page_title="카피 ROAS 분석", layout="wide")

import pandas as pd
import numpy as np
import joblib

# ==========================
# 1) 모델 / 벡터라이저 / 데이터 로드
# ==========================
@st.cache_resource
def load_artifacts():
    vectorizer = joblib.load("vectorizer.joblib")
    rf_top = joblib.load("rf_top.joblib")
    top_indices = np.load("top_indices.npy")
    
    try:
        df_model = pd.read_parquet("df_model.parquet")
    except:
        df_model = pd.read_csv("df_model.csv")
    
    return vectorizer, rf_top, top_indices, df_model

vectorizer, rf_top, top_indices, df_model = load_artifacts()

# ==========================
# 2) ROAS 등급 함수 (K-means 기준)
# ==========================
def classify_roas_level(roas):
    if roas >= 350:
        return "PERFECT"
    elif roas >= 240:
        return "GOOD"
    elif roas >= 140:
        return "EFFICIENT"
    else:
        return "BAD"

# ==========================
# 3) ROAS 예측 함수 (rf_top 사용)
# ==========================
def predict_roas_for_texts(text_list):
    X_full = vectorizer.transform(text_list)
    X_top = X_full[:, top_indices]
    preds = rf_top.predict(X_top)
    return preds

# ==========================
# 4) 단어 포함/미포함 ROAS 계산 함수
# ==========================
def roas_lift_for_word(df, word, text_col="ocr_text", roas_col="ROAS(%)"):
    # ROAS 숫자형 변환 (저장이 문자열이었을 수 있어서)
    roas = pd.to_numeric(df[roas_col], errors="coerce")

    mask = df[text_col].astype(str).str.contains(word, na=False)

    df_w  = df[mask]
    df_no = df[~mask]

    if len(df_w) == 0 or len(df_no) == 0:
        return None

    return {
        "단어": word,
        "포함_ROAS": roas[mask].mean(),
        "미포함_ROAS": roas[~mask].mean(),
        "차이(포함-미포함)": roas[mask].mean() - roas[~mask].mean(),
        "포함_count": int(mask.sum())
    }


# ==========================
# 4) === Streamlit UI ===
# ==========================
st.title("소재 카피 ROAS 분석 대시보드")
st.caption("TF-IDF + RandomForestRegressor(rf_top) 기반 텍스트 성과 분석 도구")
st.divider()

tab1, tab2, tab3 = st.tabs(
    ["1. 소재 문구 ROAS 예측", "2. BAD 소재 분류", "3. 단어별 ROAS 인사이트"]
)


# --------------------------------------------
# 탭 1: ROAS 예측
# --------------------------------------------
with tab1:
    st.subheader("카피 입력 → ROAS 예측")

    copy_input = st.text_area(
        "카피 문구를 입력하세요 (여러 줄 입력 가능)",
        height=180,
        placeholder="예)\n우리 가족 행운 팔찌 패키지 증정 이벤트\n심플하게 착용 가능한 데일리 팔찌"
    )

    if st.button("ROAS 예측하기"):
        lines = [c.strip() for c in copy_input.split("\n") if c.strip()]
        if not lines:
            st.warning("카피를 한 줄 이상 입력해 주세요.")
        else:
            preds = predict_roas_for_texts(lines)
            df_pred = pd.DataFrame({
                "카피": lines,
                "예측_ROAS(%)": preds
            })
            df_pred["등급"] = df_pred["예측_ROAS(%)"].apply(classify_roas_level)
            st.dataframe(df_pred)

# --------------------------------------------
# 탭 2: BAD 소재 분류
# --------------------------------------------
with tab2:
    st.subheader("BAD 소재 자동 탐지")

    # 👉 BAD 기준 ROAS 슬라이더
    bad_threshold = st.slider(
        "BAD 기준 ROAS (%)",
        min_value=0,
        max_value=300,
        value=140,   # 기본값: EFFICIENT 기준 아래를 BAD로 볼 수도 있고, 네 기준에 맞게 조절
        step=10
    )

    copy_input2 = st.text_area(
        "검수할 카피들을 입력하세요",
        height=180,
        key="bad_check",
        placeholder="예)\n서프라이즈로 준비한 2025 팔찌\n우리 가족 행운 팔찌 패키지 증정 이벤트"
    )

    if st.button("BAD 여부 확인하기"):
        lines = [c.strip() for c in copy_input2.split("\n") if c.strip()]
        if not lines:
            st.warning("카피를 입력해 주세요.")
        else:
            preds = predict_roas_for_texts(lines)
            df_check = pd.DataFrame({
                "카피": lines,
                "예측_ROAS(%)": preds
            })

            # 👉 슬라이더 기준으로 BAD 여부 판단
            df_check["BAD_여부"] = df_check["예측_ROAS(%)"] < bad_threshold

            st.write("### 전체 예측 결과")
            st.dataframe(df_check)

            df_bad = df_check[df_check["BAD_여부"]].sort_values("예측_ROAS(%)")

            st.write("### ⚠ BAD로 분류된 카피")
            if len(df_bad) == 0:
                st.success("BAD로 분류된 카피는 없습니다.")
            else:
                st.error(f"BAD 카피 개수: {len(df_bad)}")
                st.dataframe(df_bad)


# --------------------------------------------
# 탭 3: 단어별 ROAS 인사이트
# --------------------------------------------
with tab3:
    st.subheader("단어 포함/미포함 ROAS 비교")

    st.markdown("특정 단어들이 포함된 카피와 아닌 카피의 ROAS 차이를 확인합니다.")

    default_words = [
        "가족", "증정", "패키지", "행운", "보러가기", "확인하러",
        "커플세트", "용기와 보호", "선물", "성공", "운", "부모",
        "가기", "이벤트", "1+1", "★★★★★", "후기"
    ]

    word_text = st.text_input(
        "분석할 단어 리스트 (쉼표로 구분, 비워두면 기본 리스트 사용)",
        value=",".join(default_words)
    )

    if st.button("단어별 ROAS 계산하기"):
        words = [w.strip() for w in word_text.split(",") if w.strip()]
        results = []

        for w in words:
            r = roas_lift_for_word(df_model, w)
            if r is not None:
                results.append(r)

        if not results:
            st.warning("유효한 단어 결과가 없습니다. (해당 단어가 카피에 없을 수 있어요)")
        else:
            df_lift = pd.DataFrame(results).sort_values(
                "차이(포함-미포함)", ascending=False
            )

            st.write("### 단어별 ROAS 차이")
            st.dataframe(df_lift, use_container_width=True)

            st.write("### 추천 단어 TOP 10")
            st.dataframe(df_lift.head(10), use_container_width=True)

            st.caption("※ 차이(포함-미포함)가 높을수록 해당 단어가 들어간 카피의 ROAS가 더 높았다는 뜻입니다.")

