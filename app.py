import threading
import time
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from config import APP_NAME, GEMINI_API_KEY
from evaluation.simple_eval import simple_rag_evaluation
from pipeline.research_pipeline import PipelineCancelledError, run_research_pipeline
from rag.rag_qa import answer_followup_question
from rag.vector_store import get_embedding_model

st.set_page_config(
    page_title=APP_NAME,
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Inline SVG Icon Library (replaces emojis)
# ---------------------------------------------------------------------------
SVG_ICONS = {
    "brain_3d": """
        <svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
            <defs>
                <linearGradient id="g1" x1="0" y1="0" x2="36" y2="36" gradientUnits="userSpaceOnUse">
                    <stop offset="0%" stop-color="#818CF8"/>
                    <stop offset="100%" stop-color="#34D399"/>
                </linearGradient>
            </defs>
            <polygon points="18,3 31,10.5 31,25.5 18,33 5,25.5 5,10.5" fill="url(#g1)" fill-opacity="0.18" stroke="url(#g1)" stroke-width="1.6"/>
            <polygon points="18,3 31,10.5 18,18 5,10.5" fill="#818CF8" fill-opacity="0.22"/>
            <line x1="18" y1="18" x2="18" y2="33" stroke="#A5B4FC" stroke-width="1.4"/>
            <circle cx="18" cy="18" r="3.2" fill="#34D399"/>
            <circle cx="18" cy="6" r="2" fill="#C7D2FE"/>
            <circle cx="28" cy="12" r="2" fill="#C7D2FE"/>
            <circle cx="8" cy="12" r="2" fill="#C7D2FE"/>
        </svg>
    """,
    "hero_graphic": """
        <svg width="150" height="110" viewBox="0 0 150 110" fill="none" xmlns="http://www.w3.org/2000/svg" class="hero-svg-3d">
            <defs>
                <linearGradient id="planeA" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0%" stop-color="#6366F1" stop-opacity="0.55"/>
                    <stop offset="100%" stop-color="#4F46E5" stop-opacity="0.15"/>
                </linearGradient>
                <linearGradient id="planeB" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0%" stop-color="#10B981" stop-opacity="0.5"/>
                    <stop offset="100%" stop-color="#059669" stop-opacity="0.12"/>
                </linearGradient>
            </defs>
            <!-- Bottom isometric layer -->
            <polygon points="75,62 128,82 75,102 22,82" fill="url(#planeA)" stroke="#818CF8" stroke-width="1.2"/>
            <!-- Middle isometric layer -->
            <polygon points="75,38 128,58 75,78 22,58" fill="url(#planeB)" stroke="#34D399" stroke-width="1.2"/>
            <!-- Top isometric layer -->
            <polygon points="75,14 128,34 75,54 22,34" fill="url(#planeA)" stroke="#C7D2FE" stroke-width="1.4"/>
            <!-- Vertical data pillars -->
            <line x1="75" y1="34" x2="75" y2="82" stroke="#E2E8F0" stroke-opacity="0.45" stroke-dasharray="3 3"/>
            <circle cx="75" cy="34" r="4" fill="#A5B4FC"/>
            <circle cx="75" cy="58" r="4" fill="#6EE7B7"/>
            <circle cx="75" cy="82" r="4" fill="#818CF8"/>
        </svg>
    """,
    "settings": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#818CF8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.86 1 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>',
    "bolt": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#34D399" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
    "graph": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#A5B4FC" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/><line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/></svg>',
    "papers": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#818CF8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>',
    "chunks": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#34D399" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "shield": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#FBBF24" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "clock": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
    "warning": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#FBBF24" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "empty_cube": """
        <svg width="56" height="56" viewBox="0 0 56 56" fill="none" xmlns="http://www.w3.org/2000/svg">
            <polygon points="28,6 48,17.5 48,38.5 28,50 8,38.5 8,17.5" fill="#6366F1" fill-opacity="0.12" stroke="#818CF8" stroke-width="1.5"/>
            <polygon points="28,6 48,17.5 28,29 8,17.5" fill="#818CF8" fill-opacity="0.2"/>
            <line x1="28" y1="29" x2="28" y2="50" stroke="#818CF8" stroke-width="1.4"/>
        </svg>
    """,
}


def render_html(html: str):
    """Strip leading indentation so Markdown never treats HTML/SVG as a code block."""
    cleaned = "\n".join(line.lstrip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def section_heading(icon_key: str, text: str):
    render_html(
        f"""
        <div class="sec-heading">
            {SVG_ICONS[icon_key]}
            <span>{text}</span>
        </div>
        """
    )


# ---------------------------------------------------------------------------
# Custom CSS with 3D Depth, Perspective Tilt & Glassmorphism
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1280px;
        perspective: 1200px;
    }

    @keyframes float3d {
        0%, 100% { transform: translateY(0px) rotateX(2deg) rotateY(-3deg); }
        50% { transform: translateY(-6px) rotateX(-2deg) rotateY(3deg); }
    }

    @keyframes fadeInUp3D {
        0% {
            opacity: 0;
            transform: perspective(900px) translateY(18px) rotateX(6deg) scale(0.98);
        }
        100% {
            opacity: 1;
            transform: perspective(900px) translateY(0) rotateX(0deg) scale(1);
        }
    }

    /* Subtle 3D perspective grid backdrop */
    .stApp {
        background-image:
            radial-gradient(circle at 15% 15%, rgba(99, 102, 241, 0.12) 0%, transparent 42%),
            radial-gradient(circle at 85% 25%, rgba(16, 185, 129, 0.08) 0%, transparent 40%);
    }

    .kpi-card, .surface-card, .hero-card {
        animation: fadeInUp3D 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
    }

    /* 3D Hero Card */
    .hero-card {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.18) 0%, rgba(19, 26, 42, 0.92) 55%, rgba(16, 185, 129, 0.12) 100%);
        border: 1px solid rgba(129, 140, 248, 0.32);
        border-radius: 18px;
        padding: 1.5rem 1.85rem;
        margin-bottom: 1.5rem;
        box-shadow:
            0 20px 45px rgba(0, 0, 0, 0.45),
            0 4px 12px rgba(99, 102, 241, 0.18),
            inset 0 1px 0 rgba(255, 255, 255, 0.14);
        transform-style: preserve-3d;
        transition: transform 0.35s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.35s ease;
    }
    .hero-card:hover {
        transform: perspective(1100px) rotateX(1.2deg) translateY(-3px);
        box-shadow:
            0 26px 55px rgba(0, 0, 0, 0.55),
            0 8px 22px rgba(99, 102, 241, 0.25),
            inset 0 1px 0 rgba(255, 255, 255, 0.2);
    }
    .hero-title-row {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.45rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
        color: #F8FAFC;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #94A3B8;
        margin: 0 0 0.95rem 0;
    }
    .hero-svg-3d {
        animation: float3d 5.5s ease-in-out infinite;
        filter: drop-shadow(0 12px 20px rgba(99, 102, 241, 0.35));
        flex-shrink: 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .tech-pill {
        display: inline-block;
        padding: 0.24rem 0.7rem;
        font-size: 0.75rem;
        font-weight: 600;
        border-radius: 999px;
        background: rgba(99, 102, 241, 0.16);
        border: 1px solid rgba(129, 140, 248, 0.35);
        color: #C7D2FE;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.1);
    }

    /* 3D KPI Metric Cards */
    .kpi-card {
        background: linear-gradient(160deg, #172033 0%, #101625 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 15px;
        padding: 1.05rem 1.2rem;
        box-shadow:
            0 12px 28px rgba(0, 0, 0, 0.35),
            inset 0 1px 0 rgba(255, 255, 255, 0.08);
        transform-style: preserve-3d;
        transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease, box-shadow 0.28s ease;
    }
    .kpi-card:hover {
        transform: perspective(800px) translateY(-5px) rotateX(3deg);
        border-color: rgba(129, 140, 248, 0.5);
        box-shadow:
            0 18px 36px rgba(0, 0, 0, 0.48),
            0 6px 16px rgba(99, 102, 241, 0.22),
            inset 0 1px 0 rgba(255, 255, 255, 0.14);
    }
    .kpi-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.45rem;
    }
    .kpi-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.2;
    }

    /* Section headings with SVG */
    .sec-heading {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 1rem;
        font-weight: 650;
        color: #E2E8F0;
        margin: 0.25rem 0 0.65rem 0;
    }

    /* Quality badges */
    .badge {
        display: inline-block;
        padding: 0.2rem 0.68rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .badge-strong {
        background: rgba(16, 185, 129, 0.16);
        border: 1px solid rgba(16, 185, 129, 0.45);
        color: #6EE7B7;
    }
    .badge-medium {
        background: rgba(245, 158, 11, 0.16);
        border: 1px solid rgba(245, 158, 11, 0.45);
        color: #FCD34D;
    }
    .badge-weak {
        background: rgba(239, 68, 68, 0.16);
        border: 1px solid rgba(239, 68, 68, 0.45);
        color: #FCA5A5;
    }

    /* 3D Surface Cards */
    .surface-card {
        background: linear-gradient(160deg, #161E31 0%, #0F1523 100%);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 16px;
        padding: 2.25rem 1.5rem;
        text-align: center;
        box-shadow:
            0 16px 36px rgba(0, 0, 0, 0.4),
            inset 0 1px 0 rgba(255, 255, 255, 0.08);
    }

    /* 3D Tactile Primary Button */
    div.stButton > button[kind="primary"] {
        border-radius: 10px;
        font-weight: 600;
        box-shadow: 0 4px 0 #4338CA, 0 10px 20px rgba(99, 102, 241, 0.3);
        transition: transform 0.12s ease, box-shadow 0.12s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-1px);
        box-shadow: 0 5px 0 #4338CA, 0 14px 24px rgba(99, 102, 241, 0.4);
    }
    div.stButton > button[kind="primary"]:active {
        transform: translateY(3px);
        box-shadow: 0 1px 0 #4338CA, 0 4px 10px rgba(99, 102, 241, 0.25);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.16);
        padding-bottom: 0.25rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.55rem 1rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def warm_embedding_model():
    """Preload SentenceTransformer once per server process to avoid cold-start lag."""
    try:
        return get_embedding_model()
    except Exception:
        return None


def quality_badge_html(quality: str) -> str:
    q = (quality or "N/A").strip().lower()
    if q == "strong":
        cls = "badge-strong"
    elif q == "medium":
        cls = "badge-medium"
    elif q == "weak":
        cls = "badge-weak"
    else:
        cls = "badge-medium"
    return f'<span class="badge {cls}">{quality or "N/A"}</span>'


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_elapsed" not in st.session_state:
    st.session_state.last_elapsed = None
if "last_qa" not in st.session_state:
    st.session_state.last_qa = None
if "last_eval" not in st.session_state:
    st.session_state.last_eval = None
if "topic_input" not in st.session_state:
    st.session_state.topic_input = ""
if "active_job" not in st.session_state:
    st.session_state.active_job = None
if "was_cancelled" not in st.session_state:
    st.session_state.was_cancelled = False

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    section_heading("settings", "Pipeline Settings")

    max_results = st.slider(
        "Papers to retrieve",
        min_value=1,
        max_value=5,
        value=2,
        help="Fewer papers significantly reduces LLM latency.",
    )

    use_pdf_text = st.toggle(
        "Extract full PDF text",
        value=False,
        help="Downloads and parses arXiv PDFs for deeper RAG context, but increases run time.",
    )

    st.markdown("---")
    section_heading("bolt", "Quick Examples")
    examples = [
        "Retrieval augmented generation evaluation",
        "Agentic AI workflows with LangGraph",
        "Small language models for edge inference",
    ]
    for ex in examples:
        if st.button(ex, use_container_width=True, key=f"ex_{ex[:12]}"):
            st.session_state.topic_input = ex
            st.rerun()

    st.markdown("---")
    section_heading("graph", "Workflow Graph")
    st.caption(
        "1. **Planner** — Query optimization\n"
        "2. **Search** — arXiv retrieval\n"
        "3. **Summarizer** — Paper synthesis\n"
        "4. **Critic** — Quality gate & retry\n"
        "5. **Comparer** — Cross-paper analysis\n"
        "6. **ChromaDB** — Vector indexing\n"
        "7. **Report** — Final synthesis"
    )

warm_embedding_model()

# ---------------------------------------------------------------------------
# 3D Hero Header
# ---------------------------------------------------------------------------
render_html(
    f"""
    <div class="hero-card">
        <div>
            <div class="hero-title-row">
                {SVG_ICONS["brain_3d"]}
                <h1 class="hero-title">LangGraph RAG Research Assistant</h1>
            </div>
            <div class="hero-subtitle">
                Multi-agent arXiv literature synthesis, automated critic loop, and citation-grounded ChromaDB Q&amp;A.
            </div>
            <div class="pill-row">
                <span class="tech-pill">LangGraph Multi-Agent</span>
                <span class="tech-pill">arXiv Search</span>
                <span class="tech-pill">ChromaDB Vector RAG</span>
                <span class="tech-pill">Local LLM / Gemini</span>
            </div>
        </div>
        {SVG_ICONS["hero_graphic"]}
    </div>
    """
)

# Interactive 60fps 3D Neural-RAG Network Canvas
components.html(
    """
    <div style="position:relative;width:100%;height:190px;border-radius:16px;overflow:hidden;
                background:linear-gradient(135deg,#0d1322 0%,#131c31 60%,#0b1520 100%);
                border:1px solid rgba(129,140,248,0.28);
                box-shadow:0 16px 36px rgba(0,0,0,0.45),inset 0 1px 0 rgba(255,255,255,0.1);">
        <canvas id="rag3d" style="width:100%;height:100%;display:block;"></canvas>
        <div style="position:absolute;bottom:10px;left:14px;font-family:sans-serif;font-size:11px;
                    color:rgba(199,210,254,0.75);letter-spacing:0.06em;text-transform:uppercase;
                    pointer-events:none;">
            Interactive 3D Multi-Agent RAG Topology 
        </div>
    </div>
    <script>
    (function() {
        const canvas = document.getElementById('rag3d');
        const ctx = canvas.getContext('2d');
        let w, h, mx = 0, my = 0;

        function resize() {
            const dpr = window.devicePixelRatio || 1;
            w = canvas.clientWidth;
            h = canvas.clientHeight;
            canvas.width = w * dpr;
            canvas.height = h * dpr;
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }
        resize();
        window.addEventListener('resize', resize);

        canvas.addEventListener('mousemove', (e) => {
            const rect = canvas.getBoundingClientRect();
            mx = ((e.clientX - rect.left) / w - 0.5) * 0.9;
            my = ((e.clientY - rect.top) / h - 0.5) * 0.6;
        });

        const labels = ['Planner', 'arXiv', 'Summarizer', 'Critic', 'ChromaDB', 'Report', 'RAG Q&A'];
        const nodes = labels.map((label, i) => {
            const angle = (i / labels.length) * Math.PI * 2;
            return {
                label,
                x: Math.cos(angle) * 140,
                y: Math.sin(angle * 2) * 38,
                z: Math.sin(angle) * 140,
                color: i % 2 === 0 ? '#818CF8' : '#34D399'
            };
        });

        const particles = Array.from({length: 28}, () => ({
            x: (Math.random() - 0.5) * 380,
            y: (Math.random() - 0.5) * 130,
            z: (Math.random() - 0.5) * 260,
            r: Math.random() * 1.8 + 0.7
        }));

        let t = 0;
        function project(p, rotY, rotX) {
            const cosY = Math.cos(rotY), sinY = Math.sin(rotY);
            const cosX = Math.cos(rotX), sinX = Math.sin(rotX);
            let x1 = p.x * cosY - p.z * sinY;
            let z1 = p.z * cosY + p.x * sinY;
            let y1 = p.y * cosX - z1 * sinX;
            let z2 = z1 * cosX + p.y * sinX;
            const fov = 360;
            const scale = fov / (fov + z2 + 180);
            return { sx: w / 2 + x1 * scale, sy: h / 2 + y1 * scale, scale, z: z2 };
        }

        function draw() {
            t += 0.008;
            ctx.clearRect(0, 0, w, h);
            const rotY = t + mx;
            const rotX = 0.18 + my;

            // Background particles
            particles.forEach(pt => {
                const pr = project(pt, rotY * 0.5, rotX * 0.5);
                ctx.fillStyle = `rgba(148, 163, 184, ${Math.max(0.1, pr.scale * 0.45)})`;
                ctx.beginPath();
                ctx.arc(pr.sx, pr.sy, pt.r * pr.scale, 0, Math.PI * 2);
                ctx.fill();
            });

            const proj = nodes.map(n => ({ ...n, ...project(n, rotY, rotX) }));

            // Edges + pulsing data packets
            for (let i = 0; i < proj.length; i++) {
                const a = proj[i];
                const b = proj[(i + 1) % proj.length];
                ctx.strokeStyle = 'rgba(129, 140, 248, 0.35)';
                ctx.lineWidth = 1.3;
                ctx.beginPath();
                ctx.moveTo(a.sx, a.sy);
                ctx.lineTo(b.sx, b.sy);
                ctx.stroke();

                const pulse = (t * 1.4 + i * 0.22) % 1;
                const px = a.sx + (b.sx - a.sx) * pulse;
                const py = a.sy + (b.sy - a.sy) * pulse;
                ctx.fillStyle = '#34D399';
                ctx.beginPath();
                ctx.arc(px, py, 2.6, 0, Math.PI * 2);
                ctx.fill();
            }

            // Depth-sorted nodes
            proj.sort((a, b) => b.z - a.z).forEach(n => {
                const radius = Math.max(4, 7 * n.scale);
                ctx.shadowColor = n.color;
                ctx.shadowBlur = 14 * n.scale;
                ctx.fillStyle = n.color;
                ctx.beginPath();
                ctx.arc(n.sx, n.sy, radius, 0, Math.PI * 2);
                ctx.fill();
                ctx.shadowBlur = 0;

                ctx.font = `600 ${Math.round(11 * n.scale + 2)}px sans-serif`;
                ctx.fillStyle = `rgba(241, 245, 249, ${Math.min(1, n.scale + 0.15)})`;
                ctx.fillText(n.label, n.sx + radius + 5, n.sy + 4);
            });

            requestAnimationFrame(draw);
        }
        draw();
    })();
    </script>
    """,
    height=202,
)

if not GEMINI_API_KEY:
    st.info(
        "Note: `GEMINI_API_KEY` is not set in `.env`. If you are using the local Ollama backend (`qwen2.5:3b`), make sure Ollama is running on `localhost:11434`.",
        icon=":material/info:",
    )

# ---------------------------------------------------------------------------
# Search / Run Bar + Stop Control
# ---------------------------------------------------------------------------
active_job = st.session_state.active_job
is_running = active_job is not None and not active_job["done"]

search_col, btn_col, stop_col = st.columns([3.6, 1.0, 0.8], vertical_alignment="bottom")
with search_col:
    topic = st.text_input(
        "Research Topic",
        key="topic_input",
        placeholder="e.g. retrieval augmented generation evaluation",
        label_visibility="collapsed",
        disabled=is_running,
    )
with btn_col:
    run_button = st.button(
        "Run Research",
        type="primary",
        use_container_width=True,
        disabled=is_running,
    )
with stop_col:
    stop_button = st.button(
        "Stop",
        type="secondary",
        use_container_width=True,
        disabled=not is_running,
        help="Stop the currently running search.",
    )

if stop_button and active_job is not None:
    active_job["cancel_event"].set()
    st.session_state.active_job = None
    st.session_state.was_cancelled = True
    st.rerun()

if run_button:
    if not topic.strip():
        st.error("Please enter a research topic.")
        st.stop()

    cancel_event = threading.Event()
    job = {
        "lock": threading.Lock(),
        "cancel_event": cancel_event,
        "logs": [],
        "done": False,
        "result": None,
        "error": None,
        "cancelled": False,
        "start_time": time.perf_counter(),
        "elapsed": None,
    }

    def _run_worker(
        worker_job: dict,
        worker_topic: str,
        worker_max_results: int,
        worker_use_pdf: bool,
    ):
        def show_progress(message: str):
            elapsed_step = time.perf_counter() - worker_job["start_time"]
            with worker_job["lock"]:
                worker_job["logs"].append(f"`+{elapsed_step:.1f}s` — {message}")

        try:
            res = run_research_pipeline(
                user_topic=worker_topic,
                max_results=worker_max_results,
                use_pdf_text=worker_use_pdf,
                progress_callback=show_progress,
                cancel_event=worker_job["cancel_event"],
            )
            with worker_job["lock"]:
                worker_job["result"] = res
                worker_job["elapsed"] = time.perf_counter() - worker_job["start_time"]
        except PipelineCancelledError:
            with worker_job["lock"]:
                worker_job["cancelled"] = True
        except Exception as err:
            with worker_job["lock"]:
                worker_job["error"] = err
        finally:
            with worker_job["lock"]:
                worker_job["done"] = True

    worker = threading.Thread(
        target=_run_worker,
        args=(job, topic, max_results, use_pdf_text),
        daemon=True,
    )
    st.session_state.active_job = job
    st.session_state.was_cancelled = False
    worker.start()
    st.rerun()

if st.session_state.was_cancelled:
    st.warning("Search was stopped.", icon=":material/stop_circle:")

if active_job is not None:
    with active_job["lock"]:
        logs_snapshot = list(active_job["logs"])
        is_done = active_job["done"]
        job_result = active_job["result"]
        job_error = active_job["error"]
        job_cancelled = active_job["cancelled"]
        job_elapsed = active_job["elapsed"]

    if is_done:
        st.session_state.active_job = None
        if job_cancelled:
            st.session_state.was_cancelled = True
            st.rerun()
        elif job_error is not None:
            with st.status("Pipeline failed", state="error", expanded=True):
                for line in logs_snapshot:
                    st.write(line)
            st.error("Something went wrong while running the research pipeline.")
            st.exception(job_error)
        else:
            st.session_state.last_result = job_result
            st.session_state.last_elapsed = job_elapsed
            st.session_state.last_qa = None
            st.session_state.last_eval = None
            st.rerun()
    else:
        with st.status("Running LangGraph Research Pipeline...", expanded=True):
            if logs_snapshot:
                for line in logs_snapshot:
                    st.write(line)
            else:
                st.write("Starting research pipeline...")
        time.sleep(0.35)
        st.rerun()

# ---------------------------------------------------------------------------
# Dashboard Results
# ---------------------------------------------------------------------------
result = st.session_state.last_result

if not result:
    render_html(
        f"""
        <div class="surface-card">
            <div style="margin-bottom: 0.75rem;">{SVG_ICONS["empty_cube"]}</div>
            <div style="font-size: 1.15rem; font-weight: 600; color: #E2E8F0; margin-bottom: 0.4rem;">
                Ready to synthesize research
            </div>
            <div style="color: #94A3B8; font-size: 0.92rem;">
                Enter a topic above or pick an example from the sidebar to launch the multi-agent RAG workflow.
            </div>
        </div>
        """
    )
    st.stop()

papers = result.get("papers", [])
elapsed = st.session_state.last_elapsed
critic_quality = result.get("critic_quality", "N/A")

# 3D KPI Row
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_html(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">Papers Found</span>
                {SVG_ICONS["papers"]}
            </div>
            <div class="kpi-value">{len(papers)}</div>
        </div>
        """
    )
with k2:
    render_html(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">Indexed Chunks</span>
                {SVG_ICONS["chunks"]}
            </div>
            <div class="kpi-value">{result.get("indexed_chunk_count", 0)}</div>
        </div>
        """
    )
with k3:
    render_html(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">Critic Quality</span>
                {SVG_ICONS["shield"]}
            </div>
            <div class="kpi-value">{quality_badge_html(critic_quality)}</div>
        </div>
        """
    )
with k4:
    duration_str = f"{elapsed:.1f}s" if elapsed is not None else "—"
    render_html(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <span class="kpi-label">Run Duration</span>
                {SVG_ICONS["clock"]}
            </div>
            <div class="kpi-value">{duration_str}</div>
        </div>
        """
    )

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

# Tabs
tab_report, tab_papers, tab_critic, tab_rag = st.tabs(
    [
        "Overview & Report",
        f"Papers & Summaries ({len(papers)})",
        "Critic & Comparison",
        "RAG Follow-up Q&A",
    ]
)

with tab_report:
    q_col, dl_col = st.columns([4, 1], vertical_alignment="center")
    with q_col:
        st.caption("Optimized arXiv Search Query")
        st.code(result.get("search_query", ""), language="text")
    with dl_col:
        st.download_button(
            label="Download .md",
            data=result.get("final_report", ""),
            file_name="research_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.markdown("### Final Research Report")
    with st.container(border=True):
        st.markdown(result.get("final_report", "_No report generated._"))

    errors = result.get("errors", [])
    if errors:
        section_heading("warning", "Warnings / Errors")
        for error in errors:
            st.warning(error)

with tab_papers:
    if not papers:
        st.info("No papers were retrieved for this query.")
    else:
        paper_table = pd.DataFrame(
            [
                {
                    "Title": paper["title"],
                    "Published": paper["published"],
                    "Authors": ", ".join(paper["authors"][:3])
                    + (" et al." if len(paper["authors"]) > 3 else ""),
                    "arXiv URL": paper["abs_url"],
                }
                for paper in papers
            ]
        )
        st.dataframe(
            paper_table,
            use_container_width=True,
            hide_index=True,
            column_config={
                "arXiv URL": st.column_config.LinkColumn("arXiv URL", display_text="Open Paper")
            },
        )

        st.markdown("### AI Paper Summaries")
        for index, paper in enumerate(papers, start=1):
            with st.expander(f"{index}. {paper['title']}", expanded=(index == 1)):
                meta_c1, meta_c2 = st.columns([3, 1])
                with meta_c1:
                    st.caption(f"**Authors:** {', '.join(paper['authors'])}")
                with meta_c2:
                    st.caption(f"**Published:** {paper['published']}  |  [arXiv]({paper['abs_url']})")

                if paper.get("pdf_error"):
                    st.warning(f"PDF read failed: {paper['pdf_error']}")

                st.markdown(paper.get("ai_summary", "_No summary available._"))

with tab_critic:
    c_left, c_right = st.columns([1, 2], gap="medium")
    with c_left:
        st.markdown("### Critic Review")
        with st.container(border=True):
            st.markdown(f"**Quality Rating:** {quality_badge_html(critic_quality)}", unsafe_allow_html=True)
            st.markdown("---")
            st.markdown(result.get("critic_feedback", "_No critic feedback._"))
    with c_right:
        st.markdown("### Cross-Paper Comparison")
        with st.container(border=True):
            st.markdown(result.get("comparison", "_No comparison available._"))

with tab_rag:
    if result.get("indexed_chunk_count", 0) <= 0:
        st.info("No chunks were indexed into ChromaDB for this run, so RAG follow-up Q&A is unavailable.")
    else:
        st.caption(
            f"Querying `{result['indexed_chunk_count']}` indexed chunks in ChromaDB collection `{result.get('collection_name', '')}`."
        )

        qa_col, qa_btn_col = st.columns([4, 1], vertical_alignment="bottom")
        with qa_col:
            followup_question = st.text_input(
                "Ask a follow-up question",
                placeholder="e.g. Which paper has the strongest evaluation method?",
                label_visibility="collapsed",
            )
        with qa_btn_col:
            answer_button = st.button("Ask RAG", type="primary", use_container_width=True)

        if answer_button:
            if not followup_question.strip():
                st.error("Please enter a follow-up question.")
            else:
                with st.spinner("Retrieving relevant chunks and generating answer..."):
                    qa_result = answer_followup_question(
                        collection_name=result["collection_name"],
                        question=followup_question,
                        n_results=5,
                    )
                    qa_result["question"] = followup_question
                    st.session_state.last_qa = qa_result
                    st.session_state.last_eval = None

        qa_result = st.session_state.last_qa
        if qa_result:
            with st.chat_message("user"):
                st.write(qa_result.get("question", ""))

            with st.chat_message("assistant"):
                st.markdown(qa_result["answer"])

            eval_col1, eval_col2 = st.columns([1, 4], vertical_alignment="center")
            with eval_col1:
                if st.button("Evaluate Answer", use_container_width=True):
                    with st.spinner("Evaluating RAG answer..."):
                        st.session_state.last_eval = simple_rag_evaluation(
                            question=qa_result.get("question", ""),
                            answer=qa_result.get("answer", ""),
                            sources=qa_result.get("sources", []),
                        )

            if st.session_state.last_eval:
                evaluation = st.session_state.last_eval
                with st.container(border=True):
                    st.markdown("#### RAG Evaluation")
                    e1, e2, e3 = st.columns(3)
                    e1.metric("Retrieved Sources", "Pass" if evaluation["has_sources"] else "Fail")
                    e2.metric("Uses Citations", "Pass" if evaluation["has_source_citations"] else "Fail")
                    e3.metric("Answer Length", "Pass" if evaluation["answer_length_ok"] else "Fail")
                    st.markdown(evaluation["llm_feedback"])

            st.markdown("#### Retrieved Citation Chunks")
            for source in qa_result.get("sources", []):
                metadata = source["metadata"]
                distance = source.get("distance")
                dist_str = f"{distance:.4f}" if isinstance(distance, (int, float)) else str(distance)
                with st.expander(
                    f"{source['source_id']} — Paper {metadata.get('paper_index')}: {metadata.get('title')} (dist: {dist_str})"
                ):
                    st.caption(
                        f"**Source:** {metadata.get('source')}  |  **Page:** {metadata.get('page')}  |  **URL:** {metadata.get('url')}"
                    )
                    st.write(source["text"])
