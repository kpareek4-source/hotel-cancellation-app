import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import matplotlib.pyplot as plt

st.set_page_config(page_title='Hotel Booking Cancellations', page_icon='🏨', layout='wide')
st.title('🏨 Hotel Booking Cancellation Dashboard and Predictor')

MODEL_FILE = 'cancel_model.pkl'
FEATURE_FILE = 'feature_columns.json'
INFO_FILE = 'model_info.json'
DATA_FILE = 'dashboard_data.csv'


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE) if os.path.exists(MODEL_FILE) else None


@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE) if os.path.exists(DATA_FILE) else None


model = load_model()
feature_cols = json.load(open(FEATURE_FILE)) if os.path.exists(FEATURE_FILE) else None
info = json.load(open(INFO_FILE)) if os.path.exists(INFO_FILE) else None
data = load_data()

if model is None or feature_cols is None or info is None or data is None:
    st.error('❌ One of the app files is missing: cancel_model.pkl, feature_columns.json, model_info.json or dashboard_data.csv')
    st.stop()

MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August',
          'September', 'October', 'November', 'December']
CATEGORICAL_COLS = ['arrival_date_month', 'meal', 'country', 'market_segment', 'distribution_channel',
                    'reserved_room_type', 'deposit_type', 'customer_type']

tab1, tab2, tab3 = st.tabs(['📊 Booking dashboard', '🔮 Predict a cancellation', '🏆 Model and recommendations'])

# ------------------------------------------------------------------ DASHBOARD
with tab1:
    f1, f2 = st.columns(2)
    hotel_sel = f1.multiselect('Hotel', sorted(data['hotel'].unique()), default=sorted(data['hotel'].unique()))
    year_sel = f2.multiselect('Arrival year', sorted(data['arrival_date_year'].unique()), default=sorted(data['arrival_date_year'].unique()))
    d = data[data['hotel'].isin(hotel_sel) & data['arrival_date_year'].isin(year_sel)].copy()

    if len(d) == 0:
        st.warning('No bookings for this selection.')
    else:
        d['nights'] = d['stays_in_weekend_nights'] + d['stays_in_week_nights']
        d['booking_value'] = d['adr'] * d['nights']
        lost = d.loc[d['is_canceled'] == 1, 'booking_value'].sum()

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric('Bookings', f"{len(d):,}")
        k2.metric('Cancelled', f"{int(d['is_canceled'].sum()):,}")
        k3.metric('Cancellation rate', f"{d['is_canceled'].mean():.1%}")
        k4.metric('Average daily rate', f"€{d['adr'].mean():.0f}")
        k5.metric('Room revenue lost to cancellations', f"€{lost/1e6:.1f} M")

        def rate_chart(series, title, ax, color='#c0392b', rot=0):
            (series * 100).plot.bar(ax=ax, color=color, rot=rot)
            ax.set_title(title, fontsize=11)
            ax.set_ylabel('Cancellation rate (%)')
            ax.set_xlabel('')
            for p in ax.patches:
                ax.annotate(f"{p.get_height():.0f}%", (p.get_x() + p.get_width() / 2, p.get_height()),
                            ha='center', va='bottom', fontsize=8)

        c1, c2 = st.columns(2)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        month_rate = d.groupby('arrival_date_month')['is_canceled'].mean().reindex(MONTHS).dropna()
        month_rate.index = [m[:3] for m in month_rate.index]
        rate_chart(month_rate, 'Cancellation rate by arrival month', ax)
        c1.pyplot(fig)

        fig, ax = plt.subplots(figsize=(7, 3.6))
        bands = pd.cut(d['lead_time'], [-1, 7, 30, 90, 180, 365, 1000],
                       labels=['0-7', '8-30', '31-90', '91-180', '181-365', '365+'])
        rate_chart(d.groupby(bands, observed=True)['is_canceled'].mean(), 'Cancellation rate by lead time (days before arrival)', ax)
        c2.pyplot(fig)

        c3, c4 = st.columns(2)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        rate_chart(d.groupby('deposit_type')['is_canceled'].mean().sort_values(ascending=False), 'Cancellation rate by deposit type', ax)
        c3.pyplot(fig)

        fig, ax = plt.subplots(figsize=(7, 3.6))
        rate_chart(d.groupby('market_segment')['is_canceled'].mean().sort_values(ascending=False), 'Cancellation rate by market segment', ax, rot=30)
        c4.pyplot(fig)

        c5, c6 = st.columns(2)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        rate_chart(d.groupby('total_of_special_requests')['is_canceled'].mean(), 'Cancellation rate by number of special requests', ax)
        c5.pyplot(fig)

        fig, ax = plt.subplots(figsize=(7, 3.6))
        top_c = d['country'].value_counts().head(10).index
        rate_chart(d[d['country'].isin(top_c)].groupby('country')['is_canceled'].mean().sort_values(ascending=False),
                   'Cancellation rate by guest country (top 10 by bookings)', ax)
        c6.pyplot(fig)

        st.subheader('Bookings and cancellations by hotel')
        summary = d.groupby('hotel').agg(Bookings=('is_canceled', 'size'), Cancelled=('is_canceled', 'sum'),
                                         Cancellation_rate=('is_canceled', 'mean'), Average_daily_rate=('adr', 'mean'),
                                         Average_lead_time=('lead_time', 'mean'))
        summary['Cancellation_rate'] = (summary['Cancellation_rate'] * 100).round(1).astype(str) + '%'
        st.dataframe(summary.round(1), use_container_width=True)

# ------------------------------------------------------------------ PREDICT
with tab2:
    st.header('Enter booking details')
    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader('Booking')
        hotel = st.selectbox('Hotel', ['City Hotel', 'Resort Hotel'])
        lead_time = st.number_input('Lead time (days between booking and arrival)', min_value=0, max_value=700, value=60)
        arrival_month = st.selectbox('Arrival month', MONTHS, index=6)
        weekend_nights = st.slider('Weekend nights', 0, 5, 1)
        week_nights = st.slider('Week nights', 0, 15, 2)
        reserved_room = st.selectbox('Reserved room type', ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'L', 'P'], index=0)
        adr = st.number_input('Average daily rate (€ per night)', min_value=0.0, max_value=510.0, value=100.0, step=5.0)
    with col2:
        st.subheader('Guests')
        adults = st.slider('Adults', 1, 4, 2)
        children = st.slider('Children', 0, 3, 0)
        babies = st.slider('Babies', 0, 2, 0)
        country = st.selectbox('Guest country', info['top_countries'] + ['Other'], index=0)
        is_repeated = st.selectbox('Repeat guest?', ['No', 'Yes'])
        prev_cancel = st.number_input('Previous cancellations', min_value=0, max_value=30, value=0)
        prev_not_cancel = st.number_input('Previous bookings not cancelled', min_value=0, max_value=80, value=0)
    with col3:
        st.subheader('Channel and requests')
        market_segment = st.selectbox('Market segment', ['Online TA', 'Offline TA/TO', 'Direct', 'Groups', 'Corporate', 'Complementary', 'Aviation'])
        distribution = st.selectbox('Distribution channel', ['TA/TO', 'Direct', 'Corporate', 'GDS'])
        deposit = st.selectbox('Deposit type', ['No Deposit', 'Non Refund', 'Refundable'])
        customer_type = st.selectbox('Customer type', ['Transient', 'Transient-Party', 'Contract', 'Group'])
        meal = st.selectbox('Meal plan', ['BB', 'HB', 'FB', 'SC'])
        has_agent = st.selectbox('Booked through a travel agent?', ['Yes', 'No'])
        has_company = st.selectbox('Booked through a company?', ['No', 'Yes'])
        booking_changes = st.number_input('Booking changes made', min_value=0, max_value=20, value=0)
        waiting = st.number_input('Days on waiting list', min_value=0, max_value=400, value=0)
        parking = st.slider('Car parking spaces', 0, 3, 0)
        requests = st.slider('Special requests', 0, 5, 0)

    raw = pd.DataFrame([{
        'hotel': 1 if hotel == 'City Hotel' else 0, 'lead_time': lead_time, 'arrival_date_month': arrival_month,
        'stays_in_weekend_nights': weekend_nights, 'stays_in_week_nights': week_nights,
        'adults': adults, 'children': children, 'babies': babies, 'meal': meal, 'country': country,
        'market_segment': market_segment, 'distribution_channel': distribution,
        'is_repeated_guest': 1 if is_repeated == 'Yes' else 0, 'previous_cancellations': prev_cancel,
        'previous_bookings_not_canceled': prev_not_cancel, 'reserved_room_type': reserved_room,
        'booking_changes': booking_changes, 'deposit_type': deposit, 'days_in_waiting_list': waiting,
        'customer_type': customer_type, 'adr': adr, 'required_car_parking_spaces': parking,
        'total_of_special_requests': requests, 'has_company': 1 if has_company == 'Yes' else 0,
        'has_agent': 1 if has_agent == 'Yes' else 0,
    }])

    def preprocess(raw, feature_cols):
        X = pd.get_dummies(raw, columns=CATEGORICAL_COLS, prefix=CATEGORICAL_COLS, dtype=int)
        for c in feature_cols:
            if c not in X.columns:
                X[c] = 0
        return X[feature_cols]

    if weekend_nights + week_nights == 0:
        st.warning('A booking needs at least one night.')
    elif st.button('🔍 Predict cancellation', type='primary'):
        X_pred = preprocess(raw, feature_cols)
        prob = float(model.predict_proba(X_pred)[0][1])
        pred = int(prob >= 0.5)
        r1, r2 = st.columns(2)
        r1.metric('Prediction', 'WILL CANCEL' if pred == 1 else 'WILL STAY')
        r2.metric('Estimated probability of cancellation', f"{prob:.1%}")
        st.progress(prob)
        if prob >= 0.7:
            st.error(f'⚠️ High risk of cancellation (probability {prob:.2f}). Ask for a deposit or confirm the booking closer to arrival; this room can be considered for controlled overbooking.')
        elif prob >= 0.5:
            st.warning(f'⚠️ Likely to cancel (probability {prob:.2f}). Send a reminder and offer a reason to keep the booking (for example a free upgrade or flexible date change).')
        elif prob >= 0.3:
            st.info(f'Moderate risk (probability {prob:.2f}). Keep the room but watch this booking.')
        else:
            st.success(f'✅ Low risk of cancellation (probability {prob:.2f}). Treat this room as firm in inventory planning.')
        with st.expander('Model input after preprocessing'):
            st.dataframe(X_pred, hide_index=True)
    st.caption('Decision rule: predicted to cancel when the probability is 0.50 or higher.')

# ------------------------------------------------------------------ MODEL AND RECOMMENDATIONS
with tab3:
    st.header('Selected model')
    st.markdown(f"**{info['model_name']}**, chosen as the best of six models (Random Forest and AdaBoost, each trained on real, synthetic, and real + synthetic data), scored on {info['test_rows']:,} real test bookings it never saw.")
    m = info['metrics']
    a1, a2, a3, a4, a5, a6 = st.columns(6)
    a1.metric('Accuracy', f"{m['Accuracy']:.1%}")
    a2.metric('Precision', f"{m['Precision']:.1%}")
    a3.metric('Recall', f"{m['Recall (Sensitivity)']:.1%}")
    a4.metric('Specificity', f"{m['Specificity']:.1%}")
    a5.metric('F1 score', f"{m['F1']:.3f}")
    a6.metric('ROC AUC', f"{m['ROC AUC']:.3f}")

    b1, b2 = st.columns(2)
    with b1:
        st.subheader('Confusion matrix (real test set)')
        cm = info['confusion']
        st.dataframe(pd.DataFrame({'Predicted: not cancelled': [cm['TN'], cm['FN']], 'Predicted: cancelled': [cm['FP'], cm['TP']]},
                                  index=['Actual: not cancelled', 'Actual: cancelled']), use_container_width=True)
        st.subheader('All six models compared')
        comp = pd.DataFrame(info['comparison'])
        st.dataframe(comp, hide_index=True, use_container_width=True)
    with b2:
        st.subheader('Top 10 drivers of cancellation')
        imp = pd.DataFrame(info['top_features'])
        fig, ax = plt.subplots(figsize=(6, 4))
        imp.iloc[::-1].plot.barh(x='Feature', y='Importance', ax=ax, color='#2e86c1', legend=False)
        ax.set_xlabel('Importance'); ax.set_ylabel('')
        st.pyplot(fig)

    st.header('Business recommendations for the hotel manager')
    recs = [
        ("1. Use the model's probability for controlled overbooking",
         "27.6% of clean bookings cancel, worth about €11.2 M of the €34.1 M room revenue booked. Score every new booking; add a small overbooking allowance only for rooms whose bookings score 0.7 or higher, and plan occupancy as the sum of (1 minus cancellation probability) instead of counting every booking as certain."),
        ("2. Tighten terms on long lead bookings",
         "Lead time is the strongest driver. Bookings made more than 6 months ahead cancel about 40% of the time, against 8.5% for bookings made within a week. Ask for a deposit on bookings made more than 90 days ahead and reconfirm them 30 days before arrival."),
        ("3. Move demand from online travel agents to direct booking",
         "Online TA bookings cancel at 35.4%, direct bookings at 14.8%. Offer direct booking perks (best rate, free breakfast or upgrade) and agree stricter cancellation windows with the online agencies."),
        ("4. Engage guests before arrival",
         "Guests who request parking never cancelled, and the cancellation rate falls from 33.4% with no special request to 5.6% with five. Send pre-arrival messages that invite parking, room preference and other requests; an engaged guest is far more likely to arrive."),
        ("5. Review 'Non Refund' group and agency blocks",
         "Non Refund bookings cancel 94.7% of the time: 63% of them are group bookings made through agents, about 6 months ahead. Treat these blocks as tentative in room inventory, ask agents for a names list and release unconfirmed rooms early."),
        ("6. Watch the home market and the City Hotel",
         "Bookings from Portugal cancel at 35.9% against 23.8% for other countries, and the City Hotel at 30.1% against 23.6% for the Resort Hotel. Apply the deposit and reconfirmation rules above first to these groups."),
        ("7. Train on real data; do not replace it with synthetic data",
         "Models trained only on the SDV synthetic data were no better than guessing on real bookings (recall below 6%), because the synthetic data lost the link between booking features and cancellation. Adding the synthetic rows to the real data did not improve the model either. Use synthetic data for testing and sharing, not for training this model."),
    ]
    for title, text in recs:
        st.markdown(f"**{title}**")
        st.write(text)
