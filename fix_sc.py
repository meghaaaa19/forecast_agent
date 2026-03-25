with open('agent/system_controller.py', 'r', encoding='utf-8') as f:
    content = f.read()

before = content
content = content.replace("Skipping '{col}': {e}", "Error on '{col}': {e}")

replaced = content.count("Error on '{col}': {e}")
print(f"Replacements made: {replaced}, changed: {content != before}")

with open('agent/system_controller.py', 'w', encoding='utf-8') as f:
    f.write(content)
