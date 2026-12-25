# Streamlit UI for Deep Research Agent

import random
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

load_dotenv()

from agent import ResearchSettings, build_graph
from agent.extract import KIND_LABELS

# Page config
st.set_page_config(
    page_title="Deep Research Agent",
    page_icon="🔬",
    layout="wide",
)

# Title
st.title("Deep Research Agent")
st.caption("LangGraph-powered research with optional CoVe verification")

# Rotating placeholder examples
EXAMPLE_QUERIES = [
    "What are the latest developments in quantum computing?",
    "Compare the environmental impact of electric vs hydrogen vehicles",
    "What are the key challenges in implementing AI agents in enterprise?",
    "Explain the current state of nuclear fusion research",
    "What are the pros and cons of remote work policies?",
]

# Initialize session state
if "placeholder" not in st.session_state:
    st.session_state.placeholder = random.choice(EXAMPLE_QUERIES)
if "query" not in st.session_state:
    st.session_state.query = ""
if "graph" not in st.session_state:
    # keeps every finished step in memory, so a run can pause or pick up after an error
    st.session_state.graph = build_graph(InMemorySaver())
if "run" not in st.session_state:
    st.session_state.run = None  # {config, settings} of the current run
if "error" not in st.session_state:
    st.session_state.error = None

# Sidebar configuration
with st.sidebar:
    st.header("Configuration")
    
    enable_cove = st.checkbox(
        "Enable CoVe Verification",
        value=False,
        help="Adds claim verification step (~5 extra searches)"
    )
    
    review_plan = st.checkbox(
        "Review Plan First",
        value=False,
        help="Pause to edit the planned searches before they run"
    )
    
    report_style = st.selectbox(
        "Report Style",
        options=["default", "executive", "academic", "bullet"],
        index=0,
    )
    
    max_searches = st.slider(
        "Max Searches",
        min_value=2,
        max_value=10,
        value=6,
    )
    
    max_rounds = st.slider(
        "Search Rounds",
        min_value=1,
        max_value=3,
        value=2,
        help="Rounds after the first follow up on gaps in the notes"
    )
    
    max_sources = st.slider(
        "Max Sources", 
        min_value=2,
        max_value=12,
        value=8,
    )
    
    search_provider = st.selectbox(
        "Search Provider",
        options=["tavily", "stub"],
        index=0,
        help="Use 'stub' for testing without API calls"
    )

# Main query input
query = st.text_area(
    "Research Query",
    key="query",
    height=100,
    placeholder="e.g., " + st.session_state.placeholder,
)

# Run button
col1, col2 = st.columns([1, 5])
with col1:
    run_button = st.button(
        "Run Research",
        disabled=not query.strip(),
        type="primary",
    )

def advance(step):
    """Run the graph until it finishes, pauses or fails, showing each step as it happens."""
    run = st.session_state.run
    st.session_state.error = None
    with st.status("Researching...", expanded=True) as status:
        try:
            for _, line in st.session_state.graph.stream(
                step, run["config"], context=run["settings"], stream_mode="custom", subgraphs=True,
            ):
                status.update(label=line, expanded=True)
                st.write(line)
        except Exception as e:
            st.session_state.error = str(e)
    st.rerun()

if run_button and query.strip():
    if st.session_state.run:
        # the previous run's saved steps aren't needed any more
        st.session_state.graph.checkpointer.delete_thread(
            st.session_state.run["config"]["configurable"]["thread_id"]
        )
    st.session_state.run = {
        "config": {"configurable": {"thread_id": uuid4().hex}},
        "settings": ResearchSettings(
            search_provider=search_provider,
            max_searches=max_searches,
            max_sources=max_sources,
            max_rounds=max_rounds,
            enable_cove=enable_cove,
            report_style=report_style,
            review_plan=review_plan,
        ),
    }
    advance({"query": query.strip()})

state = st.session_state.graph.get_state(st.session_state.run["config"]) if st.session_state.run else None

# Stopped part way: only the steps that didn't finish run again
if st.session_state.error:
    st.error(f"Error: {st.session_state.error}")
    if st.button("Continue From Last Step"):
        advance(None)

# Paused for plan review
elif state and state.interrupts:
    st.subheader("Planned Searches")
    edited = st.text_area(
        "One question per line. Edit, add or remove any.",
        value="\n".join(state.interrupts[0].value["questions"]),
        height=200,
    )
    if st.button("Start Searching", type="primary", disabled=not edited.strip()):
        advance(Command(resume=edited.splitlines()))

# Display results
elif state and state.values.get("status") == "complete":
    result = state.values
    report = result["report"]
    
    # Report section
    st.divider()
    st.subheader("Research Report")
    st.markdown(report)
    
    # Download button
    st.download_button(
        label="Download Report (.md)",
        data=report,
        file_name="research_report.md",
        mime="text/markdown",
    )
    
    # Sources section
    st.divider()
    sources = result["sources"]
    with st.expander(f"Sources ({len(sources)})", expanded=False):
        for i, source in enumerate(sources, 1):
            st.markdown(f"**[{i}]** [{source.get('title', 'Untitled')}]({source.get('url', '#')})")
            kind = KIND_LABELS.get(source.get("kind") or "", "")
            st.caption(" · ".join(part for part in (source.get("domain", ""), kind) if part))
    
    # Metadata footer
    st.divider()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Searches Run", len(result["search_results"]) + len(result["evidence"]))
    with col2:
        st.metric("Sources Used", len(sources))
    with col3:
        if result.get("verification_results"):
            supported = sum(1 for c in result["verification_results"] if c.get("status") == "supported")
            st.metric("Claims Supported", f"{supported}/{len(result['verification_results'])}")
        else:
            st.metric("CoVe", "Disabled")
