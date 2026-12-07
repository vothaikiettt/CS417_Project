from pathlib import Path

import pandas as pd
import streamlit as st

from predict import predict_rooms

st.set_page_config(
    page_title="Dự đoán giá phòng trọ",
    page_icon="🏠",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1080px;
        padding: 2rem 2.5rem 3rem;
    }

    .hero {
        padding: 1.6rem 1.8rem;
        margin-bottom: 1.4rem;
        border: 1px solid #dbeafe;
        border-radius: 1.25rem;
        background: linear-gradient(120deg, #eff6ff, #f8fafc);
    }

    .hero-eyebrow {
        margin: 0 0 0.4rem;
        color: #2563eb;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    .hero h1 {
        margin: 0;
        color: #0f172a;
        font-size: 2.1rem;
        line-height: 1.2;
    }

    .hero-copy {
        margin: 0.65rem 0 0;
        color: #475569;
        font-size: 1rem;
    }

    [data-testid="stForm"] {
        padding: 1.25rem;
        border: 1px solid #e2e8f0;
        border-radius: 1rem;
        background: #ffffff;
    }

    [data-testid="stFormSubmitButton"] button {
        min-height: 3rem;
        border-radius: 0.75rem;
        font-weight: 700;
    }

    [data-testid="stMetric"] {
        padding: 1rem 1.1rem;
        border: 1px solid #bfdbfe;
        border-radius: 0.9rem;
        background: #eff6ff;
    }

    @media (max-width: 768px) {
        .block-container {
            padding: 1.25rem 1rem 2rem;
        }

        [data-testid="stHorizontalBlock"] {
            flex-direction: column;
            gap: 0.4rem;
        }

        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            width: 100% !important;
            flex: 1 1 100% !important;
        }

        .hero {
            padding: 1.25rem 1rem;
            margin-bottom: 1rem;
        }

        .hero h1 {
            font-size: 1.65rem;
        }

        [data-testid="stForm"] {
            padding: 1rem 0.85rem;
        }
    }

    @media (max-width: 420px) {
        .block-container {
            padding-right: 0.75rem;
            padding-left: 0.75rem;
        }

        .hero h1 {
            font-size: 1.45rem;
        }

        [data-testid="stMetricValue"] {
            font-size: 1.8rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "processed" / "rent_clean.csv"

CATEGORICAL_COLUMNS = ["district", "campus", "room_type"]
NUMERIC_COLUMNS = ["distance_km", "electricity_price"]


@st.cache_data
def load_form_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu huấn luyện tại {DATA_PATH}.")

    data = pd.read_csv(DATA_PATH)
    required_columns = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(
            "Dữ liệu huấn luyện thiếu các cột: " + ", ".join(missing_columns)
        )

    options = {
        column: sorted(data[column].dropna().astype(str).unique().tolist())
        for column in CATEGORICAL_COLUMNS
    }
    if any(not values for values in options.values()):
        raise ValueError("Không tìm thấy đủ giá trị quận, cơ sở và loại phòng trong dữ liệu.")

    empty_numeric_columns = [
        column for column in NUMERIC_COLUMNS if not data[column].notna().any()
    ]
    if empty_numeric_columns:
        raise ValueError(
            "Dữ liệu huấn luyện không có giá trị cho: "
            + ", ".join(empty_numeric_columns)
        )

    ranges = {
        column: (float(data[column].min()), float(data[column].median()), float(data[column].max()))
        for column in NUMERIC_COLUMNS
    }
    return options, ranges


st.markdown(
    """
    <header class="hero">
        <h1>Dự đoán giá phòng trọ</h1>
        <p class="hero-copy">
            Đại học Duy Tân · Nhập thông tin phòng để xem giá tham khảo
        </p>
    </header>
    """,
    unsafe_allow_html=True,
)

try:
    form_options, training_ranges = load_form_data()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

with st.form("rent_prediction_form"):
    location_column, details_column = st.columns(2)

    with location_column:
        st.subheader("Vị trí và loại phòng")
        district = st.selectbox("Quận", form_options["district"])
        campus = st.selectbox("Cơ sở", form_options["campus"])
        room_type = st.selectbox("Loại phòng", form_options["room_type"])
        distance_km = st.number_input(
            "Khoảng cách đến trường (km)",
            min_value=0.0,
            max_value=100.0,
            value=training_ranges["distance_km"][1],
            step=0.1,
        )
        distance_min, _, distance_max = training_ranges["distance_km"]
        st.caption(
            f"Dữ liệu huấn luyện: {distance_min:g}–{distance_max:g} km."
        )

    with details_column:
        st.subheader("Chi phí và tiện ích")
        electricity_price_vnd = st.number_input(
            "Giá điện (đồng/kWh)",
            min_value=0,
            max_value=100000,
            value=int(training_ranges["electricity_price"][1] * 1000),
            step=100,
        )
        electricity_min, _, electricity_max = training_ranges["electricity_price"]
        st.caption(
            f"Dữ liệu huấn luyện: {electricity_min * 1000:g}–"
            f"{electricity_max * 1000:g} đồng/kWh."
        )

        has_mezzanine = st.checkbox("Có gác lửng")
        has_ac = st.checkbox("Có máy lạnh", value=True)
        free_hours = st.checkbox("Giờ giấc tự do", value=True)
        shared_owner = st.checkbox("Ở chung chủ")

    submitted = st.form_submit_button(
        "Dự đoán giá thuê",
        type="primary",
        use_container_width=True,
    )

if submitted:
    room = {
        "distance_km": distance_km,
        "electricity_price": electricity_price_vnd / 1000,
        "has_mezzanine": int(has_mezzanine),
        "has_ac": int(has_ac),
        "free_hours": int(free_hours),
        "shared_owner": int(shared_owner),
        "district": district,
        "campus": campus,
        "room_type": room_type,
    }

    try:
        result = predict_rooms([room])
    except FileNotFoundError as error:
        st.error(str(error))
    else:
        if not (
            training_ranges["distance_km"][0]
            <= distance_km
            <= training_ranges["distance_km"][2]
        ) or not (
            training_ranges["electricity_price"][0]
            <= room["electricity_price"]
            <= training_ranges["electricity_price"][2]
        ):
            st.warning(
                "Khoảng cách hoặc giá điện nằm ngoài phạm vi dữ liệu huấn luyện; "
                "kết quả có thể kém tin cậy hơn."
            )

        predicted_price = result.loc[0, "predicted_price_million"]
        st.divider()
        with st.container(border=True):
            st.subheader("Kết quả dự đoán")
            st.metric(
                "Giá thuê ước tính",
                f"{predicted_price:.2f} triệu đồng/tháng",
            )
            st.caption(
                f"{room_type} tại {district}, cách cơ sở {campus} "
                f"{distance_km:g} km."
            )
