"""The PatchProof environment's tool schemas, in OpenAI function form.

This module is the single source of truth for the tool list the SFT warm-start
rows render under ``tools_field: tools``. It must stay byte-for-byte what the
environment registers, so SFT rows show the same ``<tools>`` block the GRPO
rollouts and the eval render.

The list mirrors :meth:`PatchProofEnvironment.__init__` exactly:

- ``build_session_file_tools`` (``halo/environments/tools/toolsets.py``), the
  workspace-backed ``read_file`` / ``write_file`` / ``list_files`` (the
  ``_WORKSPACE_FILE_TEXTS`` wording), in that order;
- ``build_session_code_tools(language="python", tool_name="run_code")``
  (``run_code``);
- the two custom tools ``run_tests`` and ``submit_patch`` defined inline in
  ``environment.py``.

Each entry is the exact ``NativeTool.to_openai_schema()`` output, which is what
``NativeToolUseEnvironment.get_tools_schema()`` returns and what the chat
template's ``tools=`` argument takes. This module imports nothing from Halo so
it stays testable on a CPU box without the image.
"""

from __future__ import annotations

PATCHPROOF_TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"description": "Relative path of the file to read", "type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file in the workspace (persists across turns).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"description": "Relative path of the file to write", "type": "string"},
                    "content": {"description": "Content to write to the file", "type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the workspace (optionally filtered by a path prefix).",
            "parameters": {
                "type": "object",
                "properties": {"directory": {"description": "Path prefix to filter by", "type": "string"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_code",
            "description": (
                "Execute python code in a persistent workspace that keeps files and state across turns. "
                "Use print()/stdout for output."
            ),
            "parameters": {
                "type": "object",
                "properties": {"code": {"description": "Source code to execute in the workspace", "type": "string"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": (
                "Run the visible tests against the workspace service.py. Fixes nothing; only "
                "reports which visible tests pass or fail."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_patch",
            "description": (
                "Record the full contents of a workspace file (default service.py) as your final "
                "patch submission. The hidden grader runs after the episode on exactly this file."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"description": "Workspace file to submit (default service.py)", "type": "string"}
                },
                "required": [],
            },
        },
    },
]

PATCHPROOF_TOOL_NAMES: tuple[str, ...] = tuple(schema["function"]["name"] for schema in PATCHPROOF_TOOL_SCHEMAS)
