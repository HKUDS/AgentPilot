"""Tests for the HTML to markdown conversion behind ``web_fetch``."""

from __future__ import annotations

import asyncio
import textwrap

import pytest

from openspace.tools.web_fetch_tool import (
    FetchedContent,
    HttpResponse,
    clear_web_fetch_cache,
    get_url_markdown_content,
    html_to_markdown,
)

CODE = textwrap.dedent(
    """\
    def first(items):
        for item in items:
            return item


    class Box:
        pass"""
)


def fenced(code: str) -> str:
    return f"```\n{code}\n```"


def test_code_block_keeps_lines_indentation_and_blank_lines() -> None:
    page = f"<p>Before</p>\n<pre><code class='language-python'>{CODE}\n</code></pre>\n<p>After</p>"

    assert html_to_markdown(page) == f"Before\n{fenced(CODE)}\nAfter"


def test_tags_inside_code_block_add_no_markdown() -> None:
    page = '<pre><b>def</b> <i>run</i>(x):\n    <a href="/print"><code>print</code></a>(x)</pre>'

    assert html_to_markdown(page) == fenced("def run(x):\n    print(x)")


@pytest.mark.parametrize(
    "inner",
    [
        "if x:<br>    run()<br><br>stop()",
        "if x:<br/>    run()<br/><br/>stop()",
        "if x:\r\n    run()\r\n\r\nstop()",
        "<div>if x:</div><div>    run()</div><div><br></div><div>stop()</div>",
        "if x:\n&nbsp;&nbsp;&nbsp;&nbsp;run()\n\nstop()",
    ],
    ids=["br", "self-closed br", "crlf", "one div per line", "nbsp indentation"],
)
def test_other_ways_to_write_lines_in_a_code_block(inner: str) -> None:
    assert html_to_markdown(f"<pre>{inner}</pre>") == fenced("if x:\n    run()\n\nstop()")


def test_character_references_in_code_are_decoded_once() -> None:
    assert html_to_markdown("<pre>a &lt; b\nx = '&amp;lt;'</pre>") == fenced("a < b\nx = '&lt;'")


def test_nested_pre_is_one_block() -> None:
    page = "<pre><pre class='playground'><code>fn main() {\n    run();\n}</code></pre></pre><p>After</p>"

    assert html_to_markdown(page) == fenced("fn main() {\n    run();\n}") + "\nAfter"


def test_fence_is_longer_than_backticks_in_the_code() -> None:
    assert html_to_markdown("<pre>```py\nx = 1\n```</pre>") == "````\n```py\nx = 1\n```\n````"


def test_unclosed_code_block_is_kept() -> None:
    assert html_to_markdown("<p>Before</p><pre>if x:\n    run()") == "Before\n" + fenced(
        "if x:\n    run()"
    )


def test_table_cells_are_separated_and_rows_are_lines() -> None:
    page = """
        <table>
          <thead><tr><th>Name</th><th>Default</th><th>Notes</th></tr></thead>
          <tbody>
            <tr><td><p>timeout</p></td><td><p>30</p></td><td><p>seconds</p></td></tr>
            <tr><td></td><td>5</td><td></td></tr>
            <tr>
              <td>retries</td>
              <td>3</td>
            </tr>
          </tbody>
        </table>
        <p>After</p>"""

    assert html_to_markdown(page).splitlines() == [
        "Name | Default | Notes",
        "timeout | 30 | seconds",
        "| 5 |",
        "retries | 3",
        "After",
    ]


def test_table_without_end_tags() -> None:
    page = "<table><tr><td>a<td>b<tr><td>c<td>d</table>After"

    assert html_to_markdown(page) == "a | b\nc | d\nAfter"


def test_code_block_with_line_numbers_in_a_table() -> None:
    page = "<table><tr><td><pre>1\n2</pre></td><td><pre>if x:\n    run()</pre></td></tr></table>"

    assert html_to_markdown(page) == fenced("1\n2") + "\n" + fenced("if x:\n    run()")


def test_space_between_inline_tags_is_kept() -> None:
    page = '<p>\n  Use <code>get</code> <code>post</code> or <a href="/x">this</a>\n  <b>one</b></p>'

    assert html_to_markdown(page) == "Use `get` `post` or [this](/x) **one**"


def test_fetched_page_reaches_the_model_with_its_code_intact() -> None:
    async def fetcher(url: str, signal: asyncio.Event | None) -> HttpResponse:
        body = f"<html><body><pre>{CODE}</pre></body></html>".encode()
        return HttpResponse(200, "OK", {"content-type": "text/html; charset=utf-8"}, body)

    clear_web_fetch_cache()
    try:
        result = asyncio.run(
            get_url_markdown_content("https://docs.example.com/page", fetcher=fetcher)
        )
    finally:
        clear_web_fetch_cache()

    assert isinstance(result, FetchedContent)
    assert result.content == fenced(CODE)
