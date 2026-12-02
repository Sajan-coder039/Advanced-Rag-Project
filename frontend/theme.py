import streamlit as st


MINT_BLUE_PALETTE = {
    "mint_primary": "#1FA884",
    "mint_bright": "#2EC49A",
    "mint_soft": "#E6FBF3",
    "mint_border": "#A9E8D4",
    "blue_primary": "#1D6FD8",
    "blue_deep": "#0F4C81",
    "blue_sky": "#3898EC",
    "blue_soft": "#EAF3FF",
    "blue_border": "#B8D6FA",
    "canvas": "#F3FAF8",
    "surface": "#FFFFFF",
    "text_primary": "#0E2439",
    "text_muted": "#486581",
}


def apply_mint_blue_theme() -> None:
    """Inject custom Mint Green + Blue CSS styling for the Streamlit UI."""
    st.markdown(
        """
        <style>
        /* Main background canvas with subtle mint-to-sky radial glow */
        .stApp {
            background:
                radial-gradient(circle at 12% 8%, rgba(46, 196, 154, 0.14), transparent 36%),
                radial-gradient(circle at 88% 12%, rgba(29, 111, 216, 0.13), transparent 40%),
                linear-gradient(180deg, #F3FAF8 0%, #EFF6FC 100%);
            color: #0E2439;
        }

        /* Sidebar mint-to-blue wash */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #E8F8F3 0%, #E7F1FD 100%);
            border-right: 1px solid #C6E4E2;
        }

        section[data-testid="stSidebar"] .stMarkdown h2,
        section[data-testid="stSidebar"] .stMarkdown h3 {
            color: #0F4C81;
        }

        /* Hero banner */
        .hero-banner {
            background: linear-gradient(125deg, #0F4C81 0%, #1D6FD8 52%, #1FA884 100%);
            border-radius: 18px;
            padding: 1.45rem 1.75rem;
            margin-bottom: 1.1rem;
            color: #FFFFFF;
            box-shadow: 0 12px 30px rgba(15, 76, 129, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.18);
        }

        .hero-title {
            font-size: 1.75rem;
            font-weight: 750;
            letter-spacing: -0.02em;
            margin: 0 0 0.35rem 0;
            color: #FFFFFF;
        }

        .hero-subtitle {
            font-size: 0.96rem;
            color: #E6F8F3;
            margin: 0 0 0.9rem 0;
            line-height: 1.45;
        }

        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }

        .hero-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.28rem 0.72rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(255, 255, 255, 0.16);
            color: #FFFFFF;
            border: 1px solid rgba(255, 255, 255, 0.28);
            backdrop-filter: blur(6px);
        }

        /* Metric & info cards */
        .mint-blue-card {
            background: #FFFFFF;
            border: 1px solid #C9E6E2;
            border-top: 3px solid #1FA884;
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 6px 18px rgba(15, 76, 129, 0.06);
            margin-bottom: 0.75rem;
        }

        .mint-blue-card.blue-accent {
            border-top-color: #1D6FD8;
            border-color: #C7DCF8;
        }

        .card-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #486581;
            font-weight: 700;
            margin-bottom: 0.2rem;
        }

        .card-value {
            font-size: 1.38rem;
            font-weight: 750;
            color: #0F4C81;
            margin: 0;
        }

        .card-note {
            font-size: 0.8rem;
            color: #1FA884;
            font-weight: 600;
            margin-top: 0.15rem;
        }

        /* Tabs styled with mint + blue */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
            background: rgba(255, 255, 255, 0.72);
            padding: 0.35rem;
            border-radius: 14px;
            border: 1px solid #CAE5E5;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            padding: 0.5rem 1rem;
            color: #0F4C81;
            font-weight: 600;
            background: transparent;
        }

        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #1D6FD8 0%, #1FA884 100%) !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 12px rgba(29, 111, 216, 0.24);
        }

        /* Buttons */
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #1D6FD8 0%, #1FA884 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 10px;
            font-weight: 650;
            box-shadow: 0 4px 12px rgba(29, 111, 216, 0.2);
        }

        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #1559B3 0%, #178C6D 100%);
            color: #FFFFFF;
        }

        .stButton > button[kind="secondary"] {
            background: #FFFFFF;
            color: #0F4C81;
            border: 1px solid #9ED8CE;
            border-radius: 10px;
            font-weight: 600;
        }

        .stButton > button[kind="secondary"]:hover {
            background: #E6FBF3;
            border-color: #1FA884;
            color: #0E2439;
        }

        /* Chat messages */
        [data-testid="stChatMessage"] {
            background: rgba(255, 255, 255, 0.9);
            border: 1px solid #CFE7E6;
            border-radius: 14px;
            padding: 0.85rem 1rem;
            box-shadow: 0 4px 14px rgba(15, 76, 129, 0.05);
            margin-bottom: 0.65rem;
        }

        /* Source & telemetry pills */
        .telemetry-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin: 0.5rem 0 0.75rem 0;
        }

        .chip-mint {
            display: inline-block;
            background: #E6FBF3;
            color: #0F6D54;
            border: 1px solid #9FE2CD;
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
            font-size: 0.76rem;
            font-weight: 650;
        }

        .chip-blue {
            display: inline-block;
            background: #EAF3FF;
            color: #1353A6;
            border: 1px solid #B6D4FA;
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
            font-size: 0.76rem;
            font-weight: 650;
        }

        .source-card {
            background: linear-gradient(135deg, #FAFEFD 0%, #F5F9FF 100%);
            border: 1px solid #CBE4E4;
            border-left: 4px solid #1FA884;
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.55rem;
        }

        .source-card.blue {
            border-left-color: #1D6FD8;
        }

        .source-header {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 0.4rem;
            font-size: 0.82rem;
            font-weight: 700;
            color: #0F4C81;
            margin-bottom: 0.4rem;
        }

        .source-body {
            font-size: 0.84rem;
            color: #243B53;
            line-height: 1.48;
            white-space: pre-wrap;
        }

        .source-link {
            color: #1D6FD8;
            text-decoration: none;
            font-weight: 650;
            font-size: 0.79rem;
        }

        .source-link:hover {
            color: #1FA884;
            text-decoration: underline;
        }

        /* Streamlit native metric tweak */
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #CDE6E3;
            border-radius: 12px;
            padding: 0.7rem 0.9rem;
            box-shadow: 0 4px 12px rgba(15, 76, 129, 0.04);
        }

        [data-testid="stMetricLabel"] {
            color: #486581;
            font-weight: 650;
        }

        [data-testid="stMetricValue"] {
            color: #0F4C81;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
