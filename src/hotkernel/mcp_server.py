"""HotKernel's stdio contract on top of the official Python MCP SDK."""

from __future__ import annotations

import json
import logging
from difflib import get_close_matches
from inspect import getdoc, signature
from typing import TYPE_CHECKING, Any

from jsonschema import Draft202012Validator
from mcp import MCPError
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resources import Resource, TextResource
from mcp.server.mcpserver.tools import Tool
from mcp.types import INVALID_PARAMS, CallToolResult, Completion, PromptReference, TextContent
from typing_extensions import override

from hotkernel import __version__, suggestions
from hotkernel.mcp_catalog import CATALOG, constrain_inputs, output_schema
from hotkernel.mcp_results import response, text_response

if TYPE_CHECKING:
    from collections.abc import Iterable
    from types import FunctionType

    from jsonschema.exceptions import ValidationError
    from jsonschema.protocols import Validator
    from mcp.server.mcpserver import Context
    from mcp.types import (
        CompletionArgument,
        CompletionContext,
        GetPromptResult,
        InputRequiredResult,
        ResourceTemplateReference,
    )


_LOGGER = logging.getLogger(__name__)
_EXPECTATIONS = {
    "type": "expected type {}",
    "const": "use {}",
    "minimum": "use at least {}",
    "maximum": "use at most {}",
    "exclusiveMinimum": "use a value greater than {}",
    "exclusiveMaximum": "use a value less than {}",
    "minItems": "supply at least {} item",
}


def _hint(error: ValidationError) -> str:
    """Explain the failing contract without echoing argument values or validation traces."""
    if error.validator == "required":
        missing = [key for key in error.validator_value if key not in error.instance]
        return f"Supply the required arguments {', '.join(missing)}."
    if error.validator == "additionalProperties" and isinstance(error.schema, dict):
        fields = error.schema["properties"]
        key = next(key for key in error.instance if key not in fields)
        match = get_close_matches(key, fields, n=1)
        hint = f" Did you mean {match[0]}?" if match else " See tools/list for accepted fields."
        return f"Unknown argument {key[:64]!r}.{hint}"
    field = ".".join(map(str, error.absolute_path))
    rule = error.validator
    value = error.validator_value
    if rule == "enum":
        return f"Choose one of {', '.join(value)} for {field}."
    if rule == "anyOf":
        return f"Expected {' or '.join(branch['type'] for branch in value)} for {field}."
    if rule == "uniqueItems":
        return f"Remove duplicate entries from {field}."
    expectation = _EXPECTATIONS.get(rule, "check the field in tools/list").format(value)
    return f"Invalid {field}. {expectation.capitalize()}."


def _compatible_result(result: CallToolResult, context: Context | None) -> CallToolResult:
    """Carry the full result in text for clients that predate structuredContent."""
    if context is not None and context.request_context.protocol_version in (
        "2024-11-05",
        "2025-03-26",
    ):
        encoded = json.dumps(result.structured_content, ensure_ascii=False, separators=(",", ":"))
        result.content = [TextContent(type="text", text=encoded)]
    return result


class HotKernelServer(MCPServer):
    """Register a fixed catalog and validate calls against the same schemas clients receive."""

    def __init__(
        self, functions: Iterable[FunctionType], instructions: str, kinds: tuple[str, ...]
    ) -> None:
        """Keep detailed documentation out of tools/list and serve it on demand."""
        tools: list[Tool] = []
        resources: list[Resource] = []
        self._contracts: dict[str, tuple[Validator, Validator]] = {}
        for function in functions:
            name = function.__name__
            entry = CATALOG[name]
            tool = Tool.from_function(
                text_response(function),
                title=entry.title,
                description=entry.description,
                annotations=entry.annotations,
                context_kwarg="progress" if "progress" in signature(function).parameters else None,
                structured_output=True,
            )
            constrain_inputs(tool)
            schema = output_schema(entry)
            tool.fn_metadata.output_schema = schema
            self._contracts[name] = (
                Draft202012Validator(tool.parameters),
                Draft202012Validator(schema),
            )
            tools.append(tool)
            resources.append(
                TextResource(
                    uri=f"hotkernel://tools/{name}",
                    name=name,
                    title=entry.title,
                    text=getdoc(function) or entry.description,
                )
            )
        super().__init__(
            "hotkernel",
            title="HotKernel",
            version=__version__,
            instructions=instructions,
            tools=tools,
            resources=resources,
            subscriptions=False,
        )
        self._kinds = kinds
        self.completion()(self._complete)

    async def _complete(
        self,
        ref: PromptReference | ResourceTemplateReference,
        argument: CompletionArgument,
        _context: CompletionContext | None,
    ) -> Completion | None:
        if not isinstance(ref, PromptReference) or ref.name != "bottleneck":
            raise MCPError(code=INVALID_PARAMS, message="Use the bottleneck prompt.")
        if argument.name != "kind":
            return None
        return Completion(values=[k for k in self._kinds if k.startswith(argument.value)])

    @override
    async def get_prompt(
        self, name: str, arguments: dict[str, Any] | None = None, context: Context | None = None
    ) -> GetPromptResult | InputRequiredResult:
        """Reject an unknown workflow before invoking the prompt renderer."""
        if name == "bottleneck" and (
            arguments is None
            or set(arguments) != {"kind", "target"}
            or arguments["kind"] not in self._kinds
            or not isinstance(arguments["target"], str)
            or not arguments["target"].strip()
        ):
            raise MCPError(
                code=INVALID_PARAMS,
                message=f"Supply a target and choose kind from {', '.join(self._kinds)}.",
            )
        return await super().get_prompt(name, arguments, context)

    @override
    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context | None = None
    ) -> CallToolResult | InputRequiredResult:
        """Reject invalid arguments before the SDK can coerce them or discard extra fields."""
        contract = self._contracts.get(name)
        if contract is None:
            raise MCPError(code=INVALID_PARAMS, message="Unknown tool. See tools/list.")
        inputs, outputs = contract
        invalid = next(iter(inputs.iter_errors(arguments)), None)
        if invalid is not None:
            hint = _hint(invalid)
            if name == "suggest_optimizations" and invalid.validator in ("minimum", "maximum"):
                hint = suggestions.INVALID_OPTIONS
            result = response(name, {"error": hint})
        else:
            try:
                result = await super().call_tool(name, arguments, context)
            except ToolError as exc:
                _LOGGER.warning("Tool %s failed (%s)", name, type(exc.__cause__).__name__)
                result = response(name, {"error": f"{name} failed. Check the local server log."})
        if not isinstance(result, CallToolResult):
            return result
        if not outputs.is_valid(result.structured_content):
            result = response(name, {"error": f"{name} returned data outside its output schema."})
        return _compatible_result(result, context)
