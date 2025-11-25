import json
from ollama import Client
from typing import List, Dict, Any


# ===== FUNKCE, KTERÉ MŮŽE LLM VOLAT =====

def do_math(math_problem: str):
    """Take a math problem and use code to return the correct answer"""
    try:
        result = eval(math_problem)
        return {"problem": math_problem, "result": result}
    except Exception as e:
        return {"error": f"Cannot solve: {str(e)}"}


def count_characters(text: str):
    """Count the number of characters in a text"""
    count = len(text)
    return {"text": text, "character_count": count}


def reverse_text(text: str):
    """Reverse a text"""
    reversed_text = text[::-1]
    return {"original": text, "reversed": reversed_text}


# ===== DEFINICE TOOLS PRO LLM =====

tools = [
    {
        "type": "function",
        "function": {
            "name": "do_math",
            "description": "Take a math problem and use code to return the correct answer",
            "parameters": {
                "type": "object",
                "properties": {
                    "math_problem": {
                        "type": "string",
                        "description": "Math problem to solve"
                    }
                },
                "required": ["math_problem"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "count_characters",
            "description": "Count the number of characters in a text using code to be accurate",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Text to count characters in"
                    }
                },
                "required": ["text"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "reverse_text",
            "description": "Reverse a text using code to be accurate",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "Text to reverse"
                    }
                },
                "required": ["text"]
            }
        }
    }
]


# ===== MAPOVÁNÍ JMEN NA FUNKCE =====

available_functions = {
    "do_math": do_math,
    "count_characters": count_characters,
    "reverse_text": reverse_text
}


# ===== REACT AGENT TŘÍDA =====

class ReactAgent:
    """A ReAct (Reason and Act) agent that handles tool calls with Ollama."""
    
    def __init__(self, model: str, host: str):
        self.model = model
        self.client = Client(host=host)
        self.max_iterations = 10  # Prevent infinite loops
    
    def run(self, messages: List[Dict[str, Any]]) -> str:
        """
        Run the ReAct loop until we get a final answer.

        The agent will:
        1. Call the LLM
        2. If tool calls are returned, execute them
        3. Add results to conversation and repeat
        4. Continue until LLM returns only text (no tool calls)
        """
        iteration =  0
        
        while iteration < self.max_iterations:
            iteration += 1
            print(f"\n{'='*60}")
            print(f"Iteration {iteration}")
            print(f"{'='*60}")
            
            # KROK 1: Zavolej LLM
            response = self.client.chat(
                model=self.model,
                messages=messages,
                tools=tools
            )
            
            response_message = response.message
            print(f"LLM Response: {response_message}")
            
            # KROK 2: Zkontroluj, jestli LLM chce zavolat funkci
            if hasattr(response_message, 'tool_calls') and response_message.tool_calls:
                # LLM chce použít funkci!
                print(f"\n🔧 LLM wants to call {len(response_message.tool_calls)} tool(s)")
                
                # Přidej assistant zprávu s tool_calls do historie
                messages.append(response_message)
                
                # KROK 3: Zpracuj VŠECHNY tool calls
                for tool_call in response_message.tool_calls:
                    function_name = tool_call.function.name
                    function_args = tool_call.function.arguments
                    
                    print(f"\n📞 Calling: {function_name}")
                    print(f"   Arguments: {function_args}")
                    
                    # Zavolej funkci
                    if function_name in available_functions:
                        function_to_call = available_functions[function_name]
                        
                        # Zavolej s argumenty
                        function_response = function_to_call(**function_args)
                        
                        print(f"   ✅ Result: {function_response}")
                        
                        # KROK 4: Přidej výsledek zpět do konverzace
                        messages.append({
                            "role": "tool",
                            "content": json.dumps(function_response)
                        })
                    else:
                        print(f"   ❌ Error: Function '{function_name}' not found!")
                        messages.append({
                            "role": "tool",
                            "content": json.dumps({"error": f"Function '{function_name}' not found"})
                        })
                
                # KROK 5: Pokračuj ve smyčce (další iterace)
                continue
            
            else:
                # LLM odpovědělo textem - HOTOVO!
                final_content = response_message.content
                
                print(f"\n{'='*60}")
                print(f"✨ Final Answer:")
                print(f"{'='*60}")
                print(final_content)
                print(f"{'='*60}\n")
                
                return final_content
        
        # Pokud dosáhneme max iterací
        error_msg = "Error: Maximum iterations reached without getting a final answer."
        print(f"\n❌ {error_msg}")
        return error_msg


# ===== HLAVNÍ PROGRAM =====

def main():
    """Spustí příklady použití ReactAgenta."""
    # Vytvoř agenta
    agent = ReactAgent("llama3.2", "http://localhost:11434")
    
    response = agent.run([
        {
             "role": "system",
             "content": (
            "You are a strict tool-using AI assistant. Follow these rules exactly:\n"
            "\n"
            "1. ALWAYS use the available tools for any operation.\n"
            "   - For math operations: use the 'do_math' function.\n"
            "   - For counting characters in text: use the 'count_characters' function.\n"
            "   - For reversing words or text: use the 'reverse_text' function.\n"
            "\n"
            "2. DO NOT perform any math manually.\n"
            "3. DO NOT count characters manually.\n"
            "4. DO NOT reverse text manually.\n"
            "5. If multiple steps are required, break them into separate tool calls.\n"
            "6. Only output final text after all necessary tool calls are completed.\n"
            "7. Never invent new tools or operations; only use the tools provided.\n"
            "\n"
            "Remember: if the task requires using a tool, you MUST use it. Manual answers are forbidden unless explicitly instructed."
            )
        },
        {
            "role": "user",
            "content": "Use tools to answer this question: how many characters are in this whole sentence? after getting the count from first task, multiply by its self and to this result add count of the characters of this word 'stigma'"
        }
    ])
    
    print(f"\n\nFinal response: {response}")


if __name__ == "__main__":
    main()
