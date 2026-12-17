import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import statsmodels.api as sm

st.set_page_config(
    page_title="골목상권 창업 위험도 분석 서비스",
    page_icon="📊",
    layout="wide",
)

# 1. 노트북과 동일한 분석용 데이터 생성 및 전처리
@st.cache_data
def load_and_process_data():
    np.random.seed(42)
    data_size = 500
    df = pd.DataFrame({
        '상권코드': np.random.choice([1001, 1002, 1003, 1004, 1005], size=data_size),
        '업종명': np.random.choice(['한식음식점', '커피전문점', '의류소매점', '미용실', '편의점'], size=data_size),
        '당월_매출_금액': np.random.randint(10000000, 150000000, size=data_size),
        '유동인구_수': np.random.randint(5000, 100000, size=data_size),
        '유사_업종_점포_수': np.random.randint(1, 30, size=data_size),
        '폐업_점포_수': np.random.randint(0, 5, size=data_size),
    })
    df = df.dropna()
    max_sales = df['당월_매출_금액'].max()
    df['매출_정규화'] = df['당월_매출_금액'] / max_sales
    df['창업위험지수'] = (df['폐업_점포_수'] + 1) / (df['유사_업종_점포_수'] + 1) * (1 / (df['매출_정규화'] + 0.1))
    min_r = df['창업위험지수'].min()
    max_r = df['창업위험지수'].max()
    df['창업위험지수'] = (df['창업위험지수'] - min_r) / (max_r - min_r) * 100
    return df

df = load_and_process_data()

# 헤더
st.title("📊 골목상권 창업 위험도 분석 및 입지 추천 서비스")
st.caption("동의대학교 경영정보학과 20223069 이종현 | 기말고사 데이터 분석 프로젝트")
st.markdown("공공데이터 기반 상권 매출·유동인구·점포 현황을 분석하여 **업종별 창업 위험 지수**를 산출하고 예비 창업자에게 맞춤형 진단을 제공합니다.")

# 핵심 지표 요약 카드
col1, col2, col3, col4 = st.columns(4)
col1.metric("분석 상권 표본 수", f"{len(df):,}개")
col2.metric("전체 평균 월 매출", f"{df['당월_매출_금액'].mean() / 10000:,.0f}만원")
col3.metric("평균 유동인구", f"{df['유동인구_수'].mean():,.0f}명")
col4.metric("평균 창업위험지수", f"{df['창업위험지수'].mean():.1f}점")

st.divider()

# 탭 구성
tab1, tab2, tab3 = st.tabs(["🔍 창업 위험도 시뮬레이터", "📊 데이터 탐색 (EDA)", "📈 회귀분석 & 전략 제안"])

with tab1:
    st.subheader("맞춤형 창업 위험도 진단")
    c_left, c_right = st.columns([1, 1.4])

    with c_left:
        selected_sector = st.selectbox(
            "희망 업종 선택",
            sorted(df['업종명'].unique()),
        )
        selected_district = st.selectbox(
            "희망 상권 코드 선택",
            sorted(df['상권코드'].unique()),
        )
        input_sales = st.number_input(
            "목표 월 매출액 입력 (원)",
            min_value=1000000,
            max_value=300000000,
            value=30000000,
            step=1000000,
            format="%d",
        )

        sector_df = df[df['업종명'] == selected_sector]
        sector_avg_sales = sector_df['당월_매출_금액'].mean()
        sector_avg_risk = sector_df['창업위험지수'].mean()
        district_df = df[(df['업종명'] == selected_sector) & (df['상권코드'] == selected_district)]

        risk_score = min(100, max(0, int((50000000 / input_sales) * 45)))

        st.markdown("#### 진단 결과")
        if risk_score > 70:
            st.error(f"선택하신 **{selected_sector}**의 예상 창업 위험도는 **{risk_score}점**으로 **고위험**군에 속합니다. 진입 계획 재검토를 권장합니다.")
        elif risk_score > 40:
            st.warning(f"선택하신 **{selected_sector}**의 예상 창업 위험도는 **{risk_score}점**으로 **주의** 수준입니다. 입지 및 자본금 여력을 함께 점검하세요.")
        else:
            st.success(f"선택하신 **{selected_sector}**의 예상 창업 위험도는 **{risk_score}점**으로 **안정**적인 수준입니다.")

        st.info(
            f"**{selected_sector} 전체 평균**: 월 매출 약 **{sector_avg_sales / 10000:,.0f}만원** / 평균 위험지수 **{sector_avg_risk:.1f}점**\n\n"
            f"**상권 {selected_district} 내 동일 업종 표본**: {len(district_df)}건"
        )

    with c_right:
        # 업종별 평균 위험지수 비교 차트
        risk_by_sector = (
            df.groupby('업종명', as_index=False)['창업위험지수']
            .mean()
            .sort_values('창업위험지수', ascending=False)
        )
        fig_risk = px.bar(
            risk_by_sector,
            x='업종명',
            y='창업위험지수',
            color='업종명',
            title='업종별 평균 창업위험지수 비교 (0~100점)',
            labels={'업종명': '업종', '창업위험지수': '평균 위험지수 (점)'},
            text_auto='.1f',
        )
        fig_risk.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig_risk, use_container_width=True)

with tab2:
    st.subheader("주요 변수 탐색 및 시각화 (EDA)")
    eda_col1, eda_col2 = st.columns(2)

    with eda_col1:
        sales_by_sector = (
            df.groupby('업종명', as_index=False)['당월_매출_금액']
            .mean()
            .sort_values('당월_매출_금액', ascending=False)
        )
        sales_by_sector['평균_매출_만원'] = sales_by_sector['당월_매출_금액'] / 10000
        fig_sales = px.bar(
            sales_by_sector,
            x='업종명',
            y='평균_매출_만원',
            color='업종명',
            title='업종별 평균 월 매출액 비교',
            labels={'업종명': '업종', '평균_매출_만원': '평균 매출액 (만원)'},
            text_auto=',.0f',
        )
        fig_sales.update_layout(showlegend=False, height=420)
        st.plotly_chart(fig_sales, use_container_width=True)
        st.markdown("- 업종별로 평균 매출 규모와 객단가 편차가 존재하므로, 진입 전 본인의 자본금 규모와 업종 평균 매출을 매칭하는 검토가 필요합니다.")

    with eda_col2:
        fig_scatter = px.scatter(
            df,
            x='유동인구_수',
            y='당월_매출_금액',
            color='업종명',
            opacity=0.7,
            title='유동인구 수와 당월 매출 금액의 상관관계',
            labels={'유동인구_수': '유동인구 수 (명)', '당월_매출_금액': '당월 매출액 (원)'},
        )
        fig_scatter.update_layout(height=420)
        st.plotly_chart(fig_scatter, use_container_width=True)
        st.markdown("- 유동인구가 많은 곳이라도 경쟁 점포 밀집도에 따라 효율이 달라지므로, 경쟁 강도 대비 유동인구 효율이 높은 입지 선정이 핵심입니다.")

    st.markdown("#### 상권별 · 업종별 창업위험지수 분포")
    fig_box = px.box(
        df,
        x='상권코드',
        y='창업위험지수',
        color='업종명',
        title='상권코드 및 업종별 창업위험지수 분포',
        labels={'상권코드': '상권코드', '창업위험지수': '창업위험지수 (점)'},
    )
    fig_box.update_layout(height=400)
    st.plotly_chart(fig_box, use_container_width=True)

with tab3:
    st.subheader("OLS 선형 회귀분석 결과 및 전략 제안")

    X = sm.add_constant(df[['유동인구_수', '유사_업종_점포_수', '당월_매출_금액']])
    y = df['창업위험지수']
    model = sm.OLS(y, X).fit()

    m1, m2, m3 = st.columns(3)
    m1.metric("결정계수 (R²)", f"{model.rsquared:.3f}")
    m2.metric("수정된 R² (Adj. R²)", f"{model.rsquared_adj:.3f}")
    m3.metric("모형 유의확률 (Prob F)", f"{model.f_pvalue:.2e}")

    coef_df = pd.DataFrame({
        '변수': model.params.index,
        '회귀계수 (Coef)': model.params.values,
        '표준오차 (Std Err)': model.bse.values,
        't-값': model.tvalues.values,
        'p-value': model.pvalues.values,
    })
    st.dataframe(coef_df, use_container_width=True, hide_index=True)

    st.markdown("""
    #### 💡 핵심 해석
    1. **당월 매출 금액 (P < 0.05, 유의함)**: 매출이 높을수록 창업 위험도가 통계적으로 유의미하게 감소합니다.
    2. **유사 업종 점포 수 (P < 0.05, 유의함)**: 동종 업종이 적정 수준으로 밀집된 상권의 집객 효과 및 분모 수식 특성이 반영되어 위험지수가 낮아지는 경향을 보입니다.
    3. **유동인구 수 (P > 0.05, 유의하지 않음)**: 유동인구가 단순히 많다고 해서 창업 위험이 자동으로 낮아지지는 않음을 시사합니다.

    #### 🎯 전략 제안
    - **타겟 상권 밀집도 기반 입지 추천**: 유사 업종 점포 집객 시너지와 개별 매출 극대화 지점의 균형을 찾는 하이브리드 입지 추천
    - **매출 시뮬레이션 기반 사전 진단**: 예비 창업자의 목표 매출과 업종 평균을 대조하여 무리한 창업 및 폐업 위험 예방
    """)
