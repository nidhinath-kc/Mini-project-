"""
AI Helper Module
Handles integration with Google Gemini API for expense insights.
"""

import google.generativeai as genai
import pandas as pd


# System prompt for the AI assistant
SYSTEM_PROMPT = """
You are an AI financial assistant helping the user analyze their expenses.
You will receive a list of expenses with fields: date, category, description, amount.
Your tasks:
- Identify spending patterns
- Highlight categories where spending is high
- Detect unusual expenses
- Give short, practical savings suggestions
- Provide insights in 5–7 bullet points
- Only use the information provided (never guess)
"""


def prepare_expense_data(df):
    """
    Convert DataFrame to a readable format for the AI.
    
    Args:
        df: DataFrame containing expenses
    
    Returns:
        str: Formatted expense data as text
    """
    if df.empty:
        return "No expenses recorded yet."
    
    # Convert DataFrame to a readable format
    expense_text = "Expense Data:\n\n"
    
    # Add summary statistics
    total = df['amount'].sum()
    count = len(df)
    expense_text += f"Total Expenses: {count}\n"
    expense_text += f"Total Amount: ₹{total:.2f}\n\n"
    
    # Add category breakdown
    category_totals = df.groupby('category')['amount'].sum().sort_values(ascending=False)
    expense_text += "Spending by Category:\n"
    for category, amount in category_totals.items():
        percentage = (amount / total) * 100
        expense_text += f"- {category}: ₹{amount:.2f} ({percentage:.1f}%)\n"
    
    expense_text += "\n"
    
    # Add individual expenses (limited to recent ones if too many)
    max_expenses = 50
    expenses_to_show = df.tail(max_expenses) if len(df) > max_expenses else df
    
    expense_text += f"Recent Expenses (showing {len(expenses_to_show)} of {len(df)}):\n"
    for _, row in expenses_to_show.iterrows():
        expense_text += f"- {row['date'].strftime('%Y-%m-%d')}: {row['category']} - {row['description']} - ₹{row['amount']:.2f}\n"
    
    return expense_text


def get_ai_insights(expenses, api_key):
    """
    Get AI-powered insights from Google Gemini API based on expense data.
    
    Args:
        expenses: DataFrame containing expense data
        api_key: Google Gemini API key
    
    Returns:
        dict: Response containing insights or error message
    """
    if expenses.empty:
        return {
            'success': False,
            'message': 'No expense data available. Add some expenses first to get AI insights.'
        }
    
    if not api_key or api_key.strip() == '':
        return {
            'success': False,
            'message': 'Please provide a valid Google Gemini API key in the sidebar.'
        }
    
    try:
        # Configure the Gemini API
        genai.configure(api_key=api_key)
        
        # Try to use the latest available Gemini model
        # Fall back to gemini-pro if newer models aren't available
        try:
            model = genai.GenerativeModel('gemini-2.0-flash')
        except:
            try:
                model = genai.GenerativeModel('gemini-1.5-pro')
            except:
                model = genai.GenerativeModel('gemini-pro')
        
        # Prepare expense data for the AI
        expense_summary = prepare_expense_data(expenses)
        
        # Prepare the prompt
        full_prompt = f"{SYSTEM_PROMPT}\n\nPlease analyze my expenses and provide insights:\n\n{expense_summary}"
        
        # Generate content using Gemini
        response = model.generate_content(
            full_prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.7,
                max_output_tokens=1000
            )
        )
        
        # Check if response was successful
        if response.text:
            insights = response.text
            
            return {
                'success': True,
                'insights': insights,
                'tokens_used': 'N/A'  # Gemini API doesn't provide token count in free tier
            }
        else:
            return {
                'success': False,
                'message': 'No response from API. Please try again.'
            }
    
    except ValueError as e:
        return {
            'success': False,
            'message': f'Invalid API key or request: {str(e)}'
        }
    
    except PermissionError as e:
        return {
            'success': False,
            'message': 'Permission denied. Please check your API key.'
        }
    
    except RuntimeError as e:
        if 'quota' in str(e).lower():
            return {
                'success': False,
                'message': 'API quota exceeded. Please try again later.'
            }
        else:
            return {
                'success': False,
                'message': f'An error occurred: {str(e)}'
            }
    
    except Exception as e:
        return {
            'success': False,
            'message': f'An error occurred: {str(e)}'
        }


def format_insights_for_display(insights_text):
    """
    Format AI insights for better display in Streamlit.
    
    Args:
        insights_text: Raw insights text from AI
    
    Returns:
        str: Formatted insights
    """
    # The insights should already be well-formatted from the AI
    # This function can be used for additional formatting if needed
    return insights_text
