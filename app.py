import streamlit as st

# ✅ 스트림릿에서 가장 먼저 호출되어야 하는 부분
st.set_page_config(page_title="카피 ROAS 분석", layout="wide")

import pandas as pd
import numpy as np
import joblib
import altair as alt   # 👈 이 줄 추가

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
st.caption("리코맨즈 메타 광고 데이터 기반 소재 문구 성과 분석 도구")
st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "1. ROAS 예측",
    "2. BAD 소재 분류",
    "3. 단어별 ROAS 인사이트",
    "4. 추천 카피 생성기"
])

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
        max_value=500,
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
# 탭 3: 단어별 ROAS 인사이트 (정리된 버전 2)
# --------------------------------------------
with tab3:
    st.subheader("단어 포함/미포함 ROAS 비교")

    st.markdown("특정 단어들이 포함된 카피와 아닌 카피의 ROAS 차이를 비교합니다.")
    st.markdown("분석할 단어 리스트를 쉼표로 입력하세요. 비워두면 기본 단어 리스트가 적용됩니다.")

    default_words = [
        "가족","증정","패키지","행운","보러가기","확인하러",
        "커플세트","용기와 보호","선물","성공","운","부모",
        "가기","이벤트","1+1","★★★★★","후기"
    ]

    word_text = st.text_input("", value=",".join(default_words))

    if st.button("단어별 ROAS 계산하기"):
        words = [w.strip() for w in word_text.split(",") if w.strip()]

        results = []
        for w in words:
            r = roas_lift_for_word(df_model, w)
            if r is not None:
                results.append(r)

        if not results:
            st.warning("유효한 단어가 없습니다.")
        else:
            df_lift = pd.DataFrame(results)

            # 숫자 반올림
            df_lift["포함_ROAS"] = df_lift["포함_ROAS"].round(1)
            df_lift["미포함_ROAS"] = df_lift["미포함_ROAS"].round(1)
            df_lift["차이(포함-미포함)"] = df_lift["차이(포함-미포함)"].round(1)

            # 화면용 테이블
            df_show = df_lift[["단어", "포함_ROAS", "미포함_ROAS", "차이(포함-미포함)"]] \
                .sort_values("차이(포함-미포함)", ascending=False)
            df_show = df_show.reset_index(drop=True)
            df_show.index = df_show.index + 1

            # 색상 스타일 함수
            def color_diff(val):
                if val > 0:
                    return "color: #E53935; font-weight: 600;"   # 빨강
                elif val < 0:
                    return "color: #757575; font-weight: 600;"   # 회색
                else:
                    return "color: gray; font-weight: 600;"

            # ================================
            # 블록 1: 추천 TOP 10 (단독 박스)
            # ================================
            st.markdown("---")
            st.markdown("### ⭐ 추천 TOP 10")

            with st.container(border=True):
                df_top10 = df_show.head(10)
                df_top10_style = (
                    df_top10.style
                    .format({
                        "포함_ROAS": "{:.1f}",
                        "미포함_ROAS": "{:.1f}",
                        "차이(포함-미포함)": "{:+.1f}",
                    })
                    .applymap(color_diff, subset=["차이(포함-미포함)"])
                )
                st.dataframe(df_top10_style, use_container_width=True)

            # ================================
            # 블록 2: 단어별 ROAS 차이 (전체) + 옆에 그래프
            # ================================
            st.markdown("---")
            st.markdown("### 📊 단어별 ROAS 차이")

            # 비율 1:1로 조정
            col_table, col_chart = st.columns([1, 1])

            with col_table:
                with st.container(border=True):
                    styled_all = (
                        df_show.style
                        .format({
                            "포함_ROAS": "{:.1f}",
                            "미포함_ROAS": "{:.1f}",
                            "차이(포함-미포함)": "{:+.1f}",
                        })
                        .applymap(color_diff, subset=["차이(포함-미포함)"])
                    )
                    st.dataframe(styled_all, use_container_width=True, height=500)

            with col_chart:
                with st.container(border=True):
                    # 가로 막대 그래프: x=차이, y=단어 (축 이름 제거)
                    chart_df = df_show.reset_index().rename(columns={"index": "순위"})

                    chart = (
                        alt.Chart(chart_df)
                        .mark_bar()
                        .encode(
                            y=alt.Y(
                                "단어:N",
                                sort="-x",      # 차이 큰 순으로 위에서 아래
                                title=None     # y축 이름 제거
                            ),
                            x=alt.X(
                                "차이(포함-미포함):Q",
                                title=None     # x축 이름 제거
                            ),
                            color=alt.condition(
                                "datum['차이(포함-미포함)'] > 0",
                                alt.value("#E53935"),   # +값: 빨강
                                alt.value("#BDBDBD"),   # -값: 회색
                            ),
                            tooltip=["순위", "단어", "포함_ROAS", "미포함_ROAS", "차이(포함-미포함)"],
                        )
                        .properties(height=500)  # 그래프 세로 조금 키우기 (원하면 조절)
                    )

                    st.altair_chart(chart, use_container_width=True)


            # ================================
            # 블록 3: 단어 그룹 분석
            # ================================
            st.markdown("---")
            st.markdown("### 📘 단어 그룹별 인사이트")

            group_map = {
                "보러가기": "CTA형", "확인하러": "CTA형", "가기": "CTA형", ">": "CTA형",
                "증정": "혜택형", "패키지": "혜택형", "이벤트": "혜택형", "1+1": "혜택형",
                "행운": "운/성취", "성공": "운/성취", "운": "운/성취",
                "가족": "감정형", "부모": "감정형",
                "후기": "후기형", "★★★★★": "후기형"
            }

            df_lift["그룹"] = df_lift["단어"].map(group_map).fillna("기타")

            def weighted_diff(g):
                return (g["차이(포함-미포함)"] * g["포함_count"]).sum() / g["포함_count"].sum()

            group_summary = (
                df_lift.groupby("그룹")
                .apply(lambda g: pd.Series({
                    "단어수": len(g),
                    "평균_포함_ROAS": g["포함_ROAS"].mean(),
                    "평균_미포함_ROAS": g["미포함_ROAS"].mean(),
                    "가중_차이": weighted_diff(g)
                }))
                .reset_index()
            )

            group_summary = group_summary.round(1)

            with st.container(border=True):
                st.dataframe(group_summary, use_container_width=True)

                group_chart = (
                    alt.Chart(group_summary)
                    .mark_bar()
                    .encode(
                        x=alt.X("그룹:N"),
                        y=alt.Y("가중_차이:Q"),
                        color=alt.condition(
                            "datum['가중_차이'] > 0",
                            alt.value("#E53935"),
                            alt.value("#BDBDBD"),
                        ),
                        tooltip=["그룹","단어수","평균_포함_ROAS","평균_미포함_ROAS","가중_차이"]
                    )
                )
                st.altair_chart(group_chart, use_container_width=True)

            st.caption("※ 가중_차이는 등장 횟수를 고려한 ROAS 상승 지표입니다.")


# --------------------------------------------
# 탭 4: 추천 카피 생성기
# --------------------------------------------
with tab4:
    st.subheader("추천 카피 생성기 (단어 조합 + ROAS 예측)")

    st.markdown(
        "고ROAS 단어 후보들을 조합해 카피를 자동으로 생성하고, "
        "모델이 예측한 ROAS 기준으로 상위 카피를 추천합니다."
    )

    # 카테고리별 단어 후보
    emo_words = ["가족", "부모", "행운", "성공", "운", "따뜻한", "소중한"]
    promo_words = ["증정", "패키지", "선물", "이벤트", "1+1", "한정수량"]
    cta_words = ["보러가기", "확인하러 가기", "지금 보기", "바로가기",">"]

    col1, col2, col3 = st.columns(3)

    with col1:
        emo_selected = st.multiselect("성취형/가족형 단어", emo_words, default=["가족", "행운"])
    with col2:
        promo_selected = st.multiselect("혜택/프로모션형 단어", promo_words, default=["증정", "1+1"])
    with col3:
        cta_selected = st.multiselect("CTA 단어", cta_words, default=["보러가기"])

    base_noun = st.text_input("상품/카테고리 명 (예: 팔찌, 목걸이, 커플세트 등)", value="팔찌")

    max_combo = st.slider("최대 생성 카피 수 (랜덤 샘플링)", 10, 100, 30, 10)

    if st.button("추천 카피 생성 & ROAS 예측"):
        # 후보 단어가 하나도 없으면 종료
        if not (emo_selected and promo_selected and cta_selected):
            st.warning("각 카테고리에서 최소 1개 이상의 단어를 선택해 주세요.")
        else:
            combos = []

            # 단순 모든 조합 생성 (필요 시 개수 제한)
            for e in emo_selected:
                for p in promo_selected:
                    for c in cta_selected:
                        text = f"{e} {promo_words[0]} {base_noun} {p} {c}"
                        # 예: "가족 증정 팔찌 선물 보러가기"
                        combos.append(text)

            # 중복 제거
            combos = list(dict.fromkeys(combos))

            # 너무 많으면 랜덤 샘플링
            if len(combos) > max_combo:
                combos = list(np.random.choice(combos, size=max_combo, replace=False))

            preds = predict_roas_for_texts(combos)

            df_gen = pd.DataFrame({
                "생성 카피": combos,
                "예측_ROAS(%)": preds
            }).sort_values("예측_ROAS(%)", ascending=False)

            df_gen["예측_ROAS(%)"] = df_gen["예측_ROAS(%)"].round(1)

            st.write("### 생성된 카피 및 예측 ROAS")
            st.dataframe(df_gen.head(30), use_container_width=True)

            st.caption(
                "※ 실제 집행 전에는 브랜드 톤앤매너, 심사 기준, 크리에이티브 검토를 반드시 진행해야 합니다."
            )
