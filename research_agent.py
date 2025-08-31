"""
    Research agent workflow using LlamaIndex and Google Gemini
    for web research and report generation.
"""

import re
import asyncio
from urllib.parse import urlparse
from llama_index.core.agent.workflow import (
    AgentOutput,
    ToolCall,
    ToolCallResult,
    AgentWorkflow,
    FunctionAgent
)
from llama_index.core.workflow import Context
from llama_index.llms.google_genai import GoogleGenAI
from google.genai import types

import aiohttp
from bs4 import BeautifulSoup

# Toggle URL validation. Set to False to store raw URLs without fetching.
VALIDATE_URLS = False

llm = GoogleGenAI(model="gemini-2.5-pro")

google_search_tool = types.Tool(
    google_search=types.GoogleSearch()
)

llm_with_search = GoogleGenAI(
    model="gemini-2.5-pro",
    generation_config=types.GenerateContentConfig(tools=[google_search_tool])
)


async def normalize_and_validate_url(url: str):
    """Normalize and validate a URL, and try to fetch a readable title.

    Returns a dict {"url": final_url, "title": title} if valid, else None.
    """
    if not url:
        return None
    candidate = url.strip().strip('.,);]')
    parsed = urlparse(candidate)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None

    # If validation is disabled, just return raw
    if not VALIDATE_URLS:
        return {"url": candidate, "title": parsed.netloc}

    title = None
    final_url = candidate
    try:
        timeout = aiohttp.ClientTimeout(total=8)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            # Try HEAD first
            try:
                async with session.head(candidate, allow_redirects=True) as resp:
                    if resp.status >= 400:
                        return None
                    final_url = str(resp.url)
            except (aiohttp.ClientError, asyncio.TimeoutError):
                # Fallback to GET if HEAD not supported
                pass

            # Fetch small body to extract <title>
            try:
                async with session.get(final_url, allow_redirects=True) as resp2:
                    if resp2.status >= 400:
                        return None
                    html = await resp2.text(errors="ignore")
                    soup = BeautifulSoup(html[:100000], "html.parser")
                    t = soup.find("title")
                    if t and t.text:
                        title = t.text.strip()
            except (aiohttp.ClientError, asyncio.TimeoutError):
                # If we cannot fetch body, keep domain as title
                pass
    except (aiohttp.ClientError, asyncio.TimeoutError):
        return None

    if not title:
        title = parsed.netloc
    return {"url": final_url, "title": title}


async def search_web(ctx: Context, query: str) -> str:
    """Useful for searching the web about a specific query or topic"""
    response = await llm_with_search.acomplete(f"""Please research given this query or topic.
    For each piece of information, provide the source URL in markdown format [title](URL).
    Do not invent or use placeholder URLs (e.g., example.com). Only include real URLs returned by the Google Search tool.
    Return the research findings with properly formatted markdown links.
    \n<query_or_topic>{query}</query_or_topic>""")
    
    # Store the search query and response for source tracking
    current_state = await ctx.store.get("state")
    if "sources" not in current_state:
        current_state["sources"] = []
    
    # Extract URLs from the response for cleaner source tracking
    response_text = str(response)
    current_state["sources"].append({
        "query": query,
        "response": response_text,
        "markdown_links": response_text  # Contains formatted markdown links
    })
    
    # Extract potential URLs (markdown links and raw URLs), validate, and store
    markdown_urls = re.findall(r"\[([^\]]+)\]\((https?://[^)]+)\)", response_text)
    raw_urls = re.findall(r"https?://[^\s)\]>\'\"]+", response_text)
    candidates = [u for (_, u) in markdown_urls] + raw_urls
    # Deduplicate while preserving order
    seen = set()
    unique_candidates = []
    for u in candidates:
        if u not in seen:
            unique_candidates.append(u)
            seen.add(u)
    
    validated = []
    if unique_candidates:
        if VALIDATE_URLS:
            results = await asyncio.gather(*[normalize_and_validate_url(u) for u in unique_candidates], return_exceptions=True)
            for res in results:
                if isinstance(res, dict) and res.get("url"):
                    validated.append(res)
        else:
            # Store raw URLs as-is
            for u in unique_candidates:
                parsed = urlparse(u)
                if parsed.scheme in ("http", "https") and parsed.netloc:
                    validated.append({"url": u, "title": parsed.netloc})
    
    if validated:
        if "source_urls" not in current_state:
            current_state["source_urls"] = []
        existing = {item.get("url") for item in current_state["source_urls"]}
        for item in validated:
            url = item.get("url")
            title = item.get("title") or url
            if url and url not in existing:
                current_state["source_urls"].append({"title": title, "url": url})
                existing.add(url)
    
    # If we still have no URLs, ask the model to output links only and parse them
    if not current_state.get("source_urls"):
        links_only = await llm_with_search.acomplete(
            f"""Provide at least 5 reputable source URLs for: {query}.
            Output only markdown links, one per line, in the form [Title](https://...).
            Do not include any text before or after, and do not use placeholder domains.
            """
        )
        links_text = str(links_only)
        found = re.findall(r"\[([^\]]+)\]\((https?://[^)]+)\)", links_text)
        if found:
            if "source_urls" not in current_state:
                current_state["source_urls"] = []
            existing = {item.get("url") for item in current_state["source_urls"]}
            for title, url in found:
                if url not in existing:
                    if VALIDATE_URLS:
                        norm = await normalize_and_validate_url(url)
                        if isinstance(norm, dict) and norm.get("url"):
                            current_state["source_urls"].append({"title": norm.get("title") or title, "url": norm["url"]})
                            existing.add(norm["url"])
                    else:
                        parsed = urlparse(url)
                        if parsed.scheme in ("http", "https") and parsed.netloc:
                            current_state["source_urls"].append({"title": title, "url": url})
                            existing.add(url)

    await ctx.store.set("state", current_state)
    
    return response

async def record_notes(ctx: Context, notes: str, notes_title: str) -> str:
    """Useful for recording notes on a given topic."""
    current_state = await ctx.store.get("state")
    if "research_notes" not in current_state:
        current_state["research_notes"] = {}
    current_state["research_notes"][notes_title] = notes
    await ctx.store.set("state", current_state)
    return "Notes recorded."

async def write_report(ctx: Context, report_content: str) -> str:
    """Useful for writing a report on a given topic."""
    current_state = await ctx.store.get("state")
    # Build numbered sources and scrub inline URLs
    sources = current_state.get("source_urls") or []
    content = report_content

    # Remove any inline markdown links and naked URLs in the body
    content = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1", content)
    content = re.sub(r"(?<!\()(?<!\[)(https?://[\w\-\./\?#&=%]+)", "", content)

    # Append numbered Sources
    if sources:
        content += "\n\n## Sources\n"
        for idx, item in enumerate(sources, start=1):
            title = item.get("title") or item.get("url")
            url = item.get("url")
            if url:
                content += f"[{idx}] {title} - {url}\n"

    current_state["report_content"] = content
    await ctx.store.set("state", current_state)
    return "Report written."

async def review_report(ctx: Context, review: str) -> str:
    """Useful for reviewing a report and providing feedback."""
    current_state = await ctx.store.get("state")
    current_state["review"] = review
    await ctx.store.set("state", current_state)
    return "Report reviewed."


research_agent = FunctionAgent(
    name="ResearchAgent",
    description="Useful for searching the web for information on a given topic and recording notes on the topic.",
    system_prompt=(
        "You are the ResearchAgent that can search the web for information on a given topic and record notes on the topic. "
        "Once notes are recorded and you are satisfied, you should hand off control to the WriteAgent to write a report on the topic."
    ),
    llm=llm,
    tools=[search_web, record_notes],
    can_handoff_to=["WriteAgent"],
)

write_agent = FunctionAgent(
    name="WriteAgent",
    description="Useful for writing a report on a given topic.",
    system_prompt=(
        "You are the WriteAgent that can write a report on a given topic. "
        "Your report should be in markdown, grounded in the research notes. "
        "Do NOT include URLs inline. Instead, use numeric citations like [1], [2], etc., "
        "that refer to the numbered entries in a '## Sources' section at the end. "
        "Do not invent any sources; only cite numbers. The '## Sources' section will be appended automatically. "
        "Once the report is written, you should get feedback at least once from the ReviewAgent."
    ),
    llm=llm,
    tools=[write_report],
    can_handoff_to=["ReviewAgent", "ResearchAgent"],
)

review_agent = FunctionAgent(
    name="ReviewAgent",
    description="Useful for reviewing a report and providing feedback.",
    system_prompt=(
        "You are the ReviewAgent that can review a report and provide feedback. "
        "Your feedback should either approve the current report or request changes "
        "for the WriteAgent to implement."
    ),
    llm=llm,
    tools=[review_report],
    can_handoff_to=["ResearchAgent","WriteAgent"],
)

agent_workflow = AgentWorkflow(
    agents=[research_agent, write_agent, review_agent],
    root_agent=research_agent.name,
    initial_state={
        "research_notes": {},
        "report_content": "Not written yet.",
        "review": "Review required.",
        "sources": [],
        "source_urls": [],
    },
)

async def main():
    """Main function to run the research agent workflow."""

    research_topic = input("Enter the research topic you'd like a report on internet: ")

    handler = agent_workflow.run(
        user_msg=research_topic
    )

    current_agent = None
    async for event in handler.stream_events():
        if (
            hasattr(event, "current_agent_name")
            and event.current_agent_name != current_agent
        ):
            current_agent = event.current_agent_name
            print(f"\n{'='*50}")
            print(f"🤖 Agent: {current_agent}")
            print(f"{'='*50}\n")
        elif isinstance(event, AgentOutput):
            if event.response.content:
                print("📤 Output:", event.response.content)
            if event.tool_calls:
                print(
                    "🛠️  Planning to use tools:",
                    [call.tool_name for call in event.tool_calls],
                )
        elif isinstance(event, ToolCallResult):
            print(f"🔧 Tool Result ({event.tool_name}):")
            print(f"  Arguments: {event.tool_kwargs}")
            print(f"  Output: {event.tool_output}")

            # Capture real URLs from tool output, validate, and store
            try:
                urls_found = []
                output = event.tool_output

                # Extract from structured outputs if present
                candidates = []
                if isinstance(output, dict):
                    candidates = [output]
                elif isinstance(output, list):
                    candidates = output
                for item in candidates:
                    if isinstance(item, dict):
                        url = item.get("link") or item.get("url")
                        if url:
                            urls_found.append(url)

                # Fallback: regex from stringified output
                text_output = str(output)
                regex_urls = re.findall(r'https?://[^\s)\]>\'\"]+', text_output)
                for u in regex_urls:
                    if u not in urls_found:
                        urls_found.append(u)

                # Validate URLs concurrently and fetch titles
                validation_tasks = [normalize_and_validate_url(u) for u in urls_found]
                validated = []
                if validation_tasks:
                    results = await asyncio.gather(*validation_tasks, return_exceptions=True)
                    for res in results:
                        if isinstance(res, dict) and res.get("url"):
                            validated.append(res)

                if validated:
                    state_update = await handler.ctx.store.get("state")
                    if "source_urls" not in state_update:
                        state_update["source_urls"] = []
                    existing = {item.get("url") for item in state_update["source_urls"]}
                    for item in validated:
                        url = item.get("url")
                        title = item.get("title") or url
                        if url and url not in existing:
                            state_update["source_urls"].append({"title": title, "url": url})
                            existing.add(url)
                    await handler.ctx.store.set("state", state_update)
            except (TypeError, ValueError):
                # Non-fatal extraction failure; continue
                pass
        elif isinstance(event, ToolCall):
            print(f"🔨 Calling Tool: {event.tool_name}")
            print(f"  With arguments: {event.tool_kwargs}")

    state = await handler.ctx.store.get("state")
    print("\n" + "="*60)
    print("📄 FINAL REPORT")
    print("="*60)
    print(state["report_content"])
    
    print("\n" + "="*60)
    print("📝 FINAL REVIEW")
    print("="*60)
    print(state["review"])
    
    print("\n" + "="*60)
    print("🔍 RESEARCH SOURCES USED")
    print("="*60)
    if state.get("source_urls"):
        print("\n### Numbered Sources (copy/paste):")
        for idx, item in enumerate(state["source_urls"], start=1):
            title = item.get("title") or item.get("url")
            url = item.get("url")
            if url:
                print(f"[{idx}] {title} - {url}")
    else:
        print("No sources recorded.")

if __name__ == "__main__":
    asyncio.run(main())
