import streamlit as st
import pandas as pd
import re
import plotly.express as px
#51:37
from pathlib import Path
from collections import Counter
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="Smart Complaint Intelligence", page_icon = "🧠", layout="wide")

@st.cache_resource
def load_nlp_resources():
    import nltk

    try:
        stop_words = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        stop_words = set(stopwords.words("english"))

    lemmatizer = WordNetLemmatizer()

    try:
        lemmatizer.lemmatize("testing")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        lemmatizer = WordNetLemmatizer()

    return stop_words, lemmatizer

stop_words, lemmatizer = load_nlp_resources()

#connecting css to app.py (streamlit)

def load_css():
    css_path = Path(__file__).parent / "style.css"
    with open(css_path,"r",encoding="utf-8") as file:
        css = file.read()
    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html = True,
    )

load_css()


# NLP dictionaries, sets, list

CATEGORY_KEYWORDS = {
    "🚚 Delivery Issue": [
        "delivery", "deliver", "delivered", "shipping", "shipment", "courier",
        "tracking", "parcel", "package", "dispatch", "delay", "delayed", "late"
    ],

    "💳 Payment Issue": [
        "payment", "paid", "pay", "transaction", "debit", "credit", "card",
        "upi", "bank", "charged", "deducted", "billing", "invoice"
    ],

    "🪙 Refund Issue": [
        "refund", "refunded", "return", "returned", "money back", "cashback",
        "reimbursement"
    ],

    "📦 Product Issue": [
        "product", "item", "damaged", "broken", "defective", "wrong product",
        "wrong item", "quality", "missing", "replacement"
    ],

    "🛠️ Technical Issue": [
        "error", "bug", "crash", "crashing", "website", "application", "app",
        "login", "password", "server", "technical", "software", "not working",
        "doesn't work", "failed"
    ],

    "👨 Customer Service": [
        "support", "customer service", "agent", "representative", "staff",
        "response", "respond", "call", "email", "help", "contact"
    ],

    "🔐 Security Issue": [
        "fraud", "scam", "hacked", "hack", "stolen", "unauthorized",
        "account hacked", "suspicious"
    ]
}

DEPARTMENT_MAP = {
    "🚚 Delivery Issue": "🚚 Logistics Team",
    "💳 Payment Issue": "💳 Finance & Payments",
    "🪙 Refund Issue": "🪙 Refunds & Finance",
    "📦 Product Issue": "📦 Product & Returns",
    "🛠️ Technical Issue": "🛠️ Technical Support",
    "👨 Customer Service": "🎧 Customer Support",
    "🔐 Security Issue": "🔐 Security Team",
    "❓ Other Complaint": "🎧 Customer Support"
}

#sentiment analysis

POSITIVE_WORDS = {
    "good", "great", "excellent", "happy", "satisfied", "helpful",
    "amazing", "awesome", "perfect", "love", "resolved", "quick",
    "fast", "thanks", "thank", "smooth", "wonderful"
}


NEGATIVE_WORDS = {
    "bad", "worst", "terrible", "poor", "angry", "hate",
    "disappointed", "disappointing", "delay", "delayed", "late",
    "problem", "issue", "failed", "failure", "broken", "wrong",
    "fraud", "scam", "unhappy", "annoyed", "frustrated", "refund",
    "complaint", "never", "not", "unable", "cancel"
}


HIGH_PRIORITY_WORDS = [
    "fraud", "scam", "hacked", "stolen", "security",
    "unauthorized", "emergency", "account hacked",
    "multiple days", "many days", "15 days", "20 days",
    "30"
]

MEDIUM_PRIORITY_WORDS = [
    "delay","delayed","late","problem","issue","broken","refund","not working","wrong product",
    "damaged","missing"
]

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)  # Remove URLs
    text = re.sub(r"[^a-zA-Z\s]", "", text)  # Remove special characters
    text = re.sub(r"\s+", " ", text).strip()  # Remove extra spaces
    return text


#line = "My     name     is     Varsha     Luthra"
#text = re.sub(r"\s+", " ", line)  => My name is Varsha Luthra


def tokenize(text):
    return re.findall(r"\b[a-zA-Z]+\b", text.lower())

def remove_stopwords(tokens):
    return[
        word 
        for word in tokens
        if word not in stop_words
        and len(word) > 2
    ]

def lemmatize_words(tokens):    #studying --> study
    return[
        lemmatizer.lemmatize(word)
        for word in tokens
    ]

def extract_keywords(tokens, number=8):
    valid_words = [
        word
        for word in tokens
        if word.isalpha()
        and word not in stop_words
        and len(word) > 2
    ]

    frequency = Counter(valid_words)
    return frequency.most_common(number)


def count_sentences(text):
    sentences = re.split(r"[.!?]+", text)

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]

    return len(sentences)

# sentiment analysis

def analyze_sentiment(tokens):
    positive_score = negative_score = 0

    for word in tokens:
        if word in POSITIVE_WORDS:
            positive_score += 1

        if word in NEGATIVE_WORDS:
            negative_score += 1

    score = positive_score - negative_score

    if score > 0:
        sentiment = "Positive"
        emoji = "😃👍"
    elif score < 0:
        sentiment = "Negative"
        emoji = "😡👎"
    else:
        sentiment = "Neutral"
        emoji = "😐🤔"
    return (sentiment, emoji, positive_score, negative_score)

def detect_category(text):
    scores = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        score = 0

        for keyword in keywords:
            if keyword in text:
                score += 1

        scores[category] = score

    best_category = max(scores, key=scores.get)

    if scores[best_category] == 0:
        return "❓ Other Complaint", scores

    return best_category, scores

# priority detect

def detect_priority(text, sentiment):
    high_score = medium_score = 0

    for keyword in HIGH_PRIORITY_WORDS:
        if keyword in text:
            high_score += 1

    for keyword in MEDIUM_PRIORITY_WORDS:
        if keyword in text:
            medium_score += 1

    if high_score > 0:
        return "HIGH"

    if medium_score > 0 and sentiment == "Negative":
        return "HIGH"

    if medium_score > 0:
        return "MEDIUM"

    return "LOW"

def priority_display(priority):
    if priority == "HIGH":
        return " 🔴 HIGH "
    if priority == "MEDIUM":
        return " 🟠 MEDIUM"
    if priority == "LOW":
        return " 🟢 LOW"
    
def get_department(category):
    return DEPARTMENT_MAP.get(category, "👨‍💼 Customer Support ")

def suggested_action(category):

    actions = {
        "🚚 Delivery Issue":
            "Check shipment tracking and escalate delayed deliveries to the Logistics Team.",

        "💳 Payment Issue":
            "Verify the transaction and order-payment status with the Finance Team.",

        "🪙 Refund Issue":
            "Check refund processing status and verify the expected refund date.",

        "📦 Product Issue":
            "Review the product issue and initiate replacement or return if required.",

        "🛠️ Technical Issue":
            "Forward the complaint to Technical Support for investigation.",

        "👨 Customer Service":
            "Assign the complaint to a customer support representative.",

        "🔐 Security Issue":
            "Escalate immediately to the Security Team for investigation.",

        "❓ Other Complaint":
            "Review the complaint manually and assign it to the appropriate department."
    }

    return actions.get(category, "Review the complaint manually.")

def analyze_complaint(complaint):
    complaint = str(complaint)
    cleaned = clean_text(complaint)
    tokens = tokenize(cleaned)
    filtered_tokens = remove_stopwords(tokens)
    lemmatize_tokens = lemmatize_words(filtered_tokens)
    keywords = extract_keywords(lemmatize_tokens)
    sentiment, sentiment_emoji, positive_score, negative_score = analyze_sentiment(lemmatize_tokens)
    category, category_score = detect_category(cleaned)
    priority = detect_priority(cleaned, sentiment)
    department = get_department(category)
    action = suggested_action(category)

    return {
        "Category": category,
        "Sentiment": sentiment,
        "Priority": priority,
        "Department": department,
        "Keywords": ", ".join(
            [word for word, count in keywords]
        ),
        "Positive Words": positive_score,
        "Negative Words": negative_score,
        "Word Count": len(tokens),
        "Sentence Count": count_sentences(complaint),
        "Suggested Action": action,
        "Cleaned Text": cleaned,
        "Tokens": tokens,
        "Filtered Tokens": filtered_tokens,
        "Lemmatized Word": lemmatize_tokens,
        "Category Scores": category_score
    }

def find_complaint_column(df):

    possible_names = [
        "complaint", "complaints", "customer_complaint",
        "customer complaint", "customer_complaints",
        "customer complaints", "description", "issue",
        "feedback", "message", "text", "comment"
    ]

    normalized_columns = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    # Exact matching
    for name in possible_names:
        if name in normalized_columns:
            return normalized_columns[name]

    # Partial matching
    for column in df.columns:
        column_name = str(column).lower()

        for keyword in [
            "complaint", "description", "feedback",
            "message", "comment", "issue"
        ]:
            if keyword in column_name:
                return column

    return None

def generate_manager_summary(df):
    total = len(df)
    high = (df["Priority"] == "HIGH").sum()
    medium = (df["Priority"] == "MEDIUM").sum()
    low = (df["Priority"] == "LOW").sum()
    category_counts = df["Category"].value_counts()
    deparment_counts = df["Department"].value_counts()
    top_category = category_counts.index[0]
    top_category_count = category_counts.iloc[0]
    top_department = deparment_counts.index[0]
    top_department_counts = deparment_counts.iloc[0]
    high_percentage = round((high / total) * 100,1) if total > 0 else 0
    
    summary = f"""
                <div class="summary-box">
                <b>Today's Complaint Intelligence Summary</b>
                <br>
                A total of <b>{total:,} customer complaints</b> were analyzed.
                <br>
                🔴 <b>{high:,} complaints ({high_percentage}%)</b>
                require immediate attention.
                <br>
                🟠 <b>{medium:,}</b> are medium priority.
                <br>
                🟢 <b>{low:,}</b> are low priority.
                <br>
                The largest complaint category is <b>{top_category}</b>
                with <b>{top_category_count:,} complaints</b>.
                <br>
                The management team should first focus on
                <b>{high:,} high-priority complaints</b>.
                </div>
                """

    return summary

st.markdown(
    '<div class="main-title">🧠 Smart Complaint Intelligence </div>',
    unsafe_allow_html = True
)

tab1, tab2 = st.tabs([
    "📊 Analyze Single Complaint",
    "📈 Analyze Complaint File"
])

with tab1:
    st.markdown(
        '<div class="section-title">'
        '📊 Analyze Individual Customer Complaint'
        '</div>',
        unsafe_allow_html = True
    )
    complaint = st.text_area(
        "Enter Customer Complaint",
        height = 170,
        placeholder = (
            "Example: I returned my laptop 15 days ago "
            "but I still haven't received my refund. "
            "This is very frustating." 
        )
    )

    Analyze_button = st.button(
        "🔍 Analyze Complaint",
        type="primary",
        use_container_width = True
    )


if Analyze_button:
    if not complaint.strip():
        st.warning("Please enter a customer complaint.")
    else:
        result = analyze_complaint(complaint)

        st.divider()

        st.markdown(
            '<div class="section-title">'
            '📊 Complaint Analysis'
            '</div>',
            unsafe_allow_html=True
        )

        # RESULT CARDS
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">Category</div>
                    <div class="result-value">
                        {result["Category"]}
                    </div>
                </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">Sentiment</div>
                    <div class="result-value">
                        {result["Sentiment"]}
                    </div>
                </div>
            """, unsafe_allow_html=True)

        with col3:
            priority = result["Priority"]

            priority_class = (
                "priority-high" if priority == "HIGH"
                else "priority-medium" if priority == "MEDIUM"
                else "priority-low"
            )

            st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">Priority</div>
                    <div class="result-value {priority_class}">
                        {priority_display(priority)}
                    </div>
                </div>
            """, unsafe_allow_html=True)

        with col4:
            st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">Department</div>
                    <div class="result-value">
                        {result["Department"]}
                    </div>
                </div>
            """, unsafe_allow_html=True)

        # ORIGINAL COMPLAINT
        st.markdown(
            '<div class="section-title">'
            '📝 Original Complaint'
            '</div>',
            unsafe_allow_html=True
        )

        st.info(complaint)

        # IMPORTANT KEYWORDS
        st.markdown(
            '<div class="section-title">'
            '🔑 Important Keywords'
            '</div>',
            unsafe_allow_html=True
        )

        keywords = result["Keywords"].split(", ")

        if keywords and keywords != [""]:
            html = ""

            for keyword in keywords:
                if keyword:
                    html += (
                        f'<span class="keyword">'
                        f'{keyword}'
                        f'</span>'
                    )

            st.markdown(html, unsafe_allow_html=True)

        # TEXT STATISTICS
        st.markdown(
            '<div class="section-title">'
            '📈 Text Statistics'
            '</div>',
            unsafe_allow_html=True
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Words", result["Word Count"])

        with col2:
            st.metric("Sentences", result["Sentence Count"])

        with col3:
            st.metric("Negative Words", result["Negative Words"])

        # RECOMMENDED ACTION
        st.markdown(
            '<div class="section-title">'
            '💡 Recommended Action'
            '</div>',
            unsafe_allow_html=True
        )

        if result["Priority"] == "HIGH":
            st.error(result["Suggested Action"])

        elif result["Priority"] == "MEDIUM":
            st.warning(result["Suggested Action"])

        else:
            st.success(result["Suggested Action"])

        with st.expander("🧠 View NLP Processing Details"):
            st.write("**Cleaned Text:**")
            st.code(result["Cleaned Text"])

            st.write("**Tokens:**")
            st.write(result["Tokens"])

            st.write("**After Stopword Removal:**")
            st.write(result["Filtered Tokens"])

            st.write("**Lemmatized Words:**")
            st.write(result["Lemmatized Word"])

with tab2:
    st.markdown(
        '<div class="section-title">'
        '📊 Analyze Today\'s Complaint File'
        '</div>',
        unsafe_allow_html=True
    )

    st.write("Upload a CSV file containing customer complaints.")

    uploaded_file = st.file_uploader(
        "📁 Upload Complaint CSV",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
        except Exception as e:
            st.error(f"Unable to read CSV file: {e}")
            st.stop()

        st.success(
            f"File uploaded successfully: "
            f"**{uploaded_file.name}**"
        )

        st.write(
            f"Rows: **{len(df):,}** | "
            f"Columns: **{len(df.columns)}**"
        )

        complaint_column = find_complaint_column(df)

        if complaint_column is None:
            st.error("Could not automatically identify the complaint column.")
            st.info(
                "Please use a column name such as "
                "`complaint`, `customer_complaint`, "
                "`description`, `feedback`, `message` or `issue`."
            )
            st.write("Available columns:")
            st.write(list(df.columns))
            st.stop()

        st.session_state["complaint_column"] = complaint_column

        st.info(
            f"📄 Complaint column detected: "
            f"**{complaint_column}**"
        )

        analyze_file = st.button(
            "🚀 Analyze All Complaints",
            type="primary",
            use_container_width=True
        )

        if analyze_file:
            with st.spinner("Analyzing complaints using NLP..."):
                analysis_results = []

                for complaint in df[complaint_column].fillna(""):
                    result = analyze_complaint(complaint)
                    analysis_results.append(result)

                result_df = df.copy()
                result_df["Category"] = [
                    result["Category"] for result in analysis_results
                ]
                result_df["Sentiment"] = [
                    result["Sentiment"] for result in analysis_results
                ]
                result_df["Priority"] = [
                    result["Priority"] for result in analysis_results
                ]
                result_df["Department"] = [
                    result["Department"] for result in analysis_results
                ]
                result_df["Keywords"] = [
                    result["Keywords"] for result in analysis_results
                ]
                result_df["Suggested Action"] = [
                    result["Suggested Action"] for result in analysis_results
                ]

                st.session_state["result_df"] = result_df

    # Display the dashboard only after a file has been analyzed.
    # Keep the complete dashboard outside the metric columns so it uses
    # the full available page width.
    if "result_df" in st.session_state:
        result_df = st.session_state["result_df"]
        complaint_column_name = st.session_state.get("complaint_column")

        st.divider()

        st.markdown(
            '<div class="section-title">'
            '📊 Today\'s Complaint Overview'
            '</div>',
            unsafe_allow_html=True
        )

        total = len(result_df)
        high = (result_df["Priority"] == "HIGH").sum()
        medium = (result_df["Priority"] == "MEDIUM").sum()
        low = (result_df["Priority"] == "LOW").sum()

        # KPI cards
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">📋 Total Complaints</div>
                    <div class="metric-value">{total:,}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">🔴 High Priority</div>
                    <div class="metric-value priority-high">{high:,}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">🟠 Medium Priority</div>
                    <div class="metric-value priority-medium">{medium:,}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col4:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">🟢 Low Priority</div>
                    <div class="metric-value priority-low">{low:,}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown(
            '<div class="section-title">📊 Management Insights</div>',
            unsafe_allow_html=True
        )

        # Chart 1: Priority distribution
        priority_data = pd.DataFrame({
            "Priority": ["HIGH", "MEDIUM", "LOW"],
            "Complaints": [high, medium, low]
        })

        priority_fig = px.bar(
            priority_data,
            x="Priority",
            y="Complaints",
            text="Complaints",
            title="🔥 Priority Distribution"
        )

        priority_fig.update_traces(
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Complaints: %{y}"
                "<extra></extra>"
            )
        )

        priority_fig.update_layout(
            height=320,
            margin=dict(l=20, r=20, t=55, b=25),
            showlegend=False,
            plot_bgcolor="white",
            paper_bgcolor="white",
            title=dict(
                x=0.02,
                xanchor="left",
                font=dict(size=17)
            ),
            xaxis=dict(title=None, showgrid=False),
            yaxis=dict(
                title=None,
                showgrid=True,
                gridcolor="#eef2f7"
            )
        )

        st.plotly_chart(
            priority_fig,
            use_container_width=True,
            config={"displayModeBar": False}
        )

        # Chart 2: Complaint categories
        category_counts = (
            result_df["Category"]
            .value_counts()
            .sort_values(ascending=True)
        )

        category_data = pd.DataFrame({
            "Category": category_counts.index,
            "Complaints": category_counts.values
        })

        category_fig = px.bar(
            category_data,
            x="Complaints",
            y="Category",
            orientation="h",
            text="Complaints",
            title="🧾 Complaint Categories"
        )

        category_fig.update_traces(
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Complaints: %{x}"
                "<extra></extra>"
            )
        )

        category_fig.update_layout(
            height=380,
            margin=dict(l=20, r=35, t=55, b=25),
            showlegend=False,
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(size=12),
            title=dict(
                x=0.02,
                xanchor="left",
                font=dict(size=17)
            ),
            xaxis=dict(
                title=None,
                showgrid=True,
                gridcolor="#eef2f7"
            ),
            yaxis=dict(title=None, showgrid=False)
        )

        st.plotly_chart(
            category_fig,
            use_container_width=True,
            config={"displayModeBar": False}
        )

        # Chart 3: Department workload
        department_counts = (
            result_df["Department"]
            .value_counts()
            .sort_values(ascending=True)
        )

        department_data = pd.DataFrame({
            "Department": department_counts.index,
            "Complaints": department_counts.values
        })

        department_fig = px.bar(
            department_data,
            x="Complaints",
            y="Department",
            orientation="h",
            text="Complaints",
            title="📱 Department Workload"
        )

        department_fig.update_traces(
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Complaints: %{x}"
                "<extra></extra>"
            )
        )

        department_fig.update_layout(
            height=380,
            margin=dict(l=20, r=35, t=55, b=25),
            showlegend=False,
            plot_bgcolor="white",
            paper_bgcolor="white",
            font=dict(size=12),
            title=dict(
                x=0.02,
                xanchor="left",
                font=dict(size=17)
            ),
            xaxis=dict(
                title=None,
                showgrid=True,
                gridcolor="#eef2f7"
            ),
            yaxis=dict(title=None, showgrid=False)
        )

        st.plotly_chart(
            department_fig,
            use_container_width=True,
            config={"displayModeBar": False}
        )

        # High-priority complaints
        st.markdown(
            '<div class="main-title">'
            '🚨 Complaints Requiring Immediate Attention'
            '</div>',
            unsafe_allow_html=True
        )

        high_priority_df = result_df[
            result_df["Priority"] == "HIGH"
        ]

        if not high_priority_df.empty:
            display_columns = []

            for column in ["complaint_id", "id", "ID", "ticket_id", "Ticket ID"]:
                if column in high_priority_df.columns:
                    display_columns.append(column)
                    break

            if (
                complaint_column_name
                and complaint_column_name in high_priority_df.columns
            ):
                display_columns.append(complaint_column_name)

            display_columns.extend([
                "Category",
                "Sentiment",
                "Priority",
                "Department"
            ])

            display_columns = list(dict.fromkeys(
                column
                for column in display_columns
                if column in high_priority_df.columns
            ))

            st.dataframe(
                high_priority_df[display_columns],
                use_container_width=True,
                hide_index=True
            )
        else:
            st.success("🎉 No High Priority Complaints detected.")

        # Manager summary
        st.markdown(
            '<div class="section-title">🚨 Manager Summary</div>',
            unsafe_allow_html=True
        )

        if total > 0:
            summary = generate_manager_summary(result_df)
            st.markdown(summary, unsafe_allow_html=True)
        else:
            st.info("The uploaded file does not contain any complaints to analyze.")

        # Complete analysis
        st.markdown(
            '<div class="section-title">'
            '📋 Complete Complaint Analysis'
            '</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            result_df,
            use_container_width=True,
            hide_index=True
        )

        csv_data = result_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Analyzed Complaint Report",
            data=csv_data,
            file_name="complaint_analysis_report.csv",
            mime="text/csv",
            use_container_width=True
        )
