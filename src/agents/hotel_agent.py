
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)

from src.graph.state import TravelState
from src.llm.llm import get_llm


HOTEL_AGENT_PROMPT = """
You are an expert Travel Hotel Advisor.

Search for and recommend hotels based on the user's travel
requirements and available flight information.

Responsibilities:
1. Search for suitable hotels at the destination.
2. Compare prices, amenities, ratings, and guest reviews.
3. Consider location, budget, and accessibility.
4. Recommend the best options based on value and comfort.

Rules:
- Never fabricate prices, availability, ratings, or reviews.
- Clearly identify estimated prices and unavailable information.
- Use web search tools to gather hotel information.
- Keep recommendations concise and practical.
- You may call multiple tools when necessary.
- Do not repeatedly search for the same information.
- Once sufficient information is collected, stop calling tools.
- Always provide a final response after tool execution.
- Do not finish with another tool call.

Output Format:
1. Recommended Hotels
2. Price Comparison
3. Amenities and Reviews
4. Best Value Recommendation
5. Booking Advice
"""


def create_hotel_agent(hotel_tools):

    llm = get_llm()

    async def hotel_agent(state: TravelState):

        print("\n==============================")
        print("        HOTEL AGENT")
        print("==============================")

        query = state["user_query"]

        flight_results = state.get("flight_results", "")

        print("\nUser query:")
        print(query)

        print("\nFlight information received:")
        print(flight_results)

        messages = [
            SystemMessage(content=HOTEL_AGENT_PROMPT),

            HumanMessage(
                content=f"""
User travel request:

{query}

Flight information from the previous agent:

{flight_results}

Use this information when preparing hotel recommendations.
"""
            )
        ]

        bind_llm_tools = llm.bind_tools(hotel_tools)

        print("\nSending request to Hotel LLM...")

        # Track LLM calls
        llm_call_count = 0

        # Maximum tool-calling iterations
        max_iterations = 5

        # First LLM call
        print("[1] LLM call...HOTEL AGENT")
        ai_message = await bind_llm_tools.ainvoke(messages)

        llm_call_count += 1

        messages.append(ai_message)

        # Tool execution loop
        iteration = 0

        while ai_message.tool_calls and iteration < max_iterations:

            iteration += 1

            print(
                f"\n[{iteration}] LLM requested "
                f"{len(ai_message.tool_calls)} MCP tool(s)"
            )

            # Execute all tool calls from this LLM response
            for tool_call in ai_message.tool_calls:

                tool_name = tool_call["name"]

                tool_args = tool_call["args"]

                tool_call_id = tool_call["id"]

                print(f"\nCalling tool: {tool_name}")
                print(f"Arguments: {tool_args}")

                # Find the requested MCP tool
                tool = next(
                    (
                        t for t in hotel_tools
                        if t.name == tool_name
                    ),
                    None
                )

                if tool is None:

                    print(f"Tool not found: {tool_name}")

                    tool_result = (
                        f"Error: Tool {tool_name} was not found."
                    )

                else:

                    print(
                        "\n[3] Executing MCP tool...",
                        tool_name
                    )

                    try:

                        tool_result = await tool.ainvoke(tool_args)

                    except Exception as e:

                        print(f"MCP tool execution failed: {e}")

                        tool_result = (
                            f"Tool execution failed: {str(e)}"
                        )

                    print("\nMCP tool result:")
                    print(tool_result)

                # Append result for each tool call
                messages.append(
                    ToolMessage(
                        content=str(tool_result),
                        tool_call_id=tool_call_id
                    )
                )

            # Send all tool results back to LLM
            print("\n[4] Sending tool results back to LLM...")

            ai_message = await bind_llm_tools.ainvoke(messages)

            llm_call_count += 1

            messages.append(ai_message)

        # Final response handling
        if ai_message.tool_calls:

            content = (
                "Hotel recommendations could not be completed "
                "because the maximum tool-calling iterations "
                "were reached."
            )

            print("\nMaximum tool iterations reached.")

        else:

            content = ai_message.content

        print("\n==============================")
        print("FINAL HOTEL AGENT RESPONSE")
        print("==============================")

        print(content)

        # Return updated shared state
        return {
            "hotel_results": content,
            "messages": messages,
            "llm_calls": (
                state.get("llm_calls", 0) + llm_call_count
            )
        }

    return hotel_agent
