import streamlit as st
import pandas as pd

st.title('📊 골목상권 창업 위험도 분석 서비스')
st.markdown('예비 창업자분들을 위해 업종 및 상권 데이터를 분석하여 실시간으로 위험도를 측정해 드립니다.')

# 입력 UI 구성
selected_sector = st.selectbox('희망 업종 선택', ['한식음식점', '커피전문점', '의류소매점', '미용실', '편의점'])
input_sales = st.number_input('목표 월 매출액 입력(원)', min_value=1, value=30000000, step=1000000)

# 분석 결과 출력 (가상 수식 적용)
risk_score = min(100, max(0, int((50000000 / input_sales) * 45)))

st.subheader('🔍 매칭 분석 결과')
if risk_score > 70:
    st.error(f'선택하신 {selected_sector}의 예상 창업 위험도는 {risk_score}점으로 **고위험**군에 속합니다. 진입 계획 재검토를 권장합니다.')
else:
    st.success(f'선택하신 {selected_sector}의 예상 창업 위험도는 {risk_score}점으로 **안정**적인 수준입니다.')
