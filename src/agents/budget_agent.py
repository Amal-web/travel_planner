
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage,
)

from src.graph.state import TravelState
from src.llm.llm import get_llm


BUDGET_AGENT_PROMPT = """
You are a Budget Planning Agent in a multi-agent travel planner.

Your responsibility is to coordinate travel budget analysis.

You receive information from:
- Flight Agent
- Hotel Agent
- Weather Agent

Rules:

1. Understand the user's original travel request.
2. Review the information provided by the other agents.
3. You MUST use the available Budget MCP tools when the
   required information is available.
4. Use the provided travel information as the primary source.
5. Never calculate or invent travel prices yourself.
6. Never assume missing costs are zero.
7. Never pass fabricated values to the Budget MCP tools.
8. If required cost information is missing, clearly identify
   what is missing instead of inventing values.
9. After receiving MCP results, provide a clear and concise
   budget analysis.
10. Do not repeatedly call the same tool with identical arguments.
11. Once you have sufficient MCP results, provide the final answer.

Your job is to coordinate budget analysis, not to replace
the calculation logic inside the Budget MCP server.

Output:
1. Total estimated trip cost (if available).
2. Expense breakdown.
3. Daily budget (if available).
4. Missing cost information.
5. Practical cost-saving recommendations.
"""


def create_budget_agent(budget_tools):

    llm = get_llm()

    async def budget_agent(state: TravelState):

        print("\n==============================")
        print("       BUDGET AGENT")
        print("==============================")

        query = state["user_query"]

        flight_results = state.get("flight_results", "")
        hotel_results = state.get("hotel_results", "")
        weather_results = state.get("weather_results", "")

        messages = [
            SystemMessage(content=BUDGET_AGENT_PROMPT),

            HumanMessage(
                content=f"""
User Query:
{query}

Flight Results:
{flight_results or "Not available"}

Hotel Results:
{hotel_results or "Not available"}

Weather Results:
{weather_results or "Not available"}

Analyze the available travel information.

Use the Budget MCP tools for calculations when the
required cost information is available.

Do not invent missing costs or pass zero for missing values.
"""
            )
        ]

        bind_llm_tools = llm.bind_tools(budget_tools)

        # Track actual LLM calls
        llm_call_count = 0

        # Prevent infinite tool-calling loops
        max_iterations = 5
        iteration = 0

        print("\n[1] Sending request to LLM... Budget Agent")

        ai_message = await bind_llm_tools.ainvoke(messages)
        llm_call_count += 1

        messages.append(ai_message)

        # Continue until the LLM produces a final response
        while ai_message.tool_calls and iteration < max_iterations:

            iteration += 1

            print(f"\n[2] Tool-calling iteration: {iteration}")

            # Execute all tool calls requested in this LLM response
            for tool_call in ai_message.tool_calls:

                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                tool_call_id = tool_call["id"]

                print(f"\nRequested MCP tool: {tool_name}")
                print(f"Tool arguments: {tool_args}")

                # Find the requested tool
                selected_tool = next(
                    (
                        t for t in budget_tools
                        if t.name == tool_name
                    ),
                    None
                )

                if selected_tool is None:

                    print(f"Tool {tool_name} not found!")

                    messages.append(
                        ToolMessage(
                            content=f"Error: Tool {tool_name} was not found.",
                            tool_call_id=tool_call_id
                        )
                    )

                    continue

                # Execute MCP tool
                try:

                    print(f"\n[3] Executing MCP tool: {tool_name}")

                    tool_result = await selected_tool.ainvoke(tool_args)

                    print("\nMCP tool result:")
                    print(tool_result)

                    messages.append(
                        ToolMessage(
                            content=str(tool_result),
                            tool_call_id=tool_call_id
                        )
                    )

                except Exception as e:

                    error_message = f"Error executing {tool_name}: {str(e)}"

                    print(error_message)

                    messages.append(
                        ToolMessage(
                            content=error_message,
                            tool_call_id=tool_call_id
                        )
                    )

            # Send all tool results back to the LLM
            print(
                "\n[4] Sending MCP results back to LLM..."
            )

            ai_message = await bind_llm_tools.ainvoke(messages)

            llm_call_count += 1

            messages.append(ai_message)

        # Prepare final response
        if ai_message.tool_calls:

            content = (
                "Budget analysis could not be completed because "
                "the maximum tool-calling iterations were reached. "
                "Please review the available cost information."
            )

        elif ai_message.content:

            content = ai_message.content

        else:

            content = (
                "The Budget Agent did not generate a final analysis. "
                "Please check the MCP tool results and LLM response."
            )

        print("\n==============================")
        print("       BUDGET ANALYSIS")
        print("==============================")

        print(content)

        return {
            "budget_analysis": content,
            "messages": messages,
            "llm_calls": state.get("llm_calls", 0) + llm_call_count,
        }

    return budget_agent
