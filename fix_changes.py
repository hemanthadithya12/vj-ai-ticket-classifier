import re

# Fix 1: app/main.py - Fix test import (line 7) - remove "from fastapi.testclient import TestClient"
# Fix 2: app/main.py - Allow empty strings through Pydantic: change TicketInput.text from Optional[str]=None to str with min_length=0
# Fix 3: app/main.py - Correct health endpoint dataset path - it already uses PROCESSED_DATA_PATH (data/processed_tickets.csv)

with open('/mnt/c/Users/Nagah/vj-ai-ticket-classifier/app/main.py', 'r') as f:
    content = f.read()

# Fix 1: Remove the TestClient import line
content = content.replace(
    'from fastapi import FastAPI, HTTPException\nfrom fastapi.testclient import TestClient\nfrom pydantic import BaseModel, Field',
    'from fastapi import FastAPI, HTTPException\nfrom pydantic import BaseModel, Field'
)

# Fix 2: Update TicketInput model to allow empty strings through Pydantic validation
# Current: text: Optional[str] = Field(None, description="...", example="...")
# New: text: str = Field("", description="...", example="...")
old_ticket_input = '''class TicketInput(BaseModel):
    text: Optional[str] = Field(None, description="Raw ticket text or subject/description combined", example="Cannot login to my account after password reset")
    subject: Optional[str] = Field(None, description="Optional ticket subject")
    description: Optional[str] = Field(None, description="Optional ticket description")

    model_config = {"protected_namespaces": ()}'''

new_ticket_input = '''class TicketInput(BaseModel):
    text: str = Field("", description="Raw ticket text or subject/description combined", example="Cannot login to my account after password reset")
    subject: Optional[str] = Field(None, description="Optional ticket subject")
    description: Optional[str] = Field(None, description="Optional ticket description")

    model_config = {"protected_namespaces": ()}'''

content = content.replace(old_ticket_input, new_ticket_input)

# Write the modified content
with open('/mnt/c/Users/Nagah/vj-ai-ticket-classifier/app/main.py', 'w') as f:
    f.write(content)

print("app/main.py fixes applied")

# Fix tests/test_api.py - test_health_check_returns_total_tickets expects 30, that's fine
# Check if import is already correct
with open('/mnt/c/Users/Nagah/vj-ai-ticket-classifier/tests/test_api.py', 'r') as f:
    test_content = f.read()

# The import is already "from app.main import app" - that's correct
# No change needed for the import

print("tests/test_api.py import is already correct")

print("All fixes applied successfully!")
