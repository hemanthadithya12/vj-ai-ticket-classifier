with open('/mnt/c/Users/Nagah/vj-ai-ticket-classifier/app/main.py', 'r') as f:
    content = f.read()

# Find the two route definitions and swap them
# First, get the preview route
preview_route = '''@app.get("/tickets/preview")
def get_tickets_preview(limit: int = 10):
    """
    Return a preview of tickets with count.
    Returns up to 'limit' tickets (default 10).
    """
    if df_processed.empty:
        return {"count": 0, "tickets": []}

    preview_tickets = df_processed.head(limit).to_dict(orient='records')
    return {
        "count": len(preview_tickets),
        "tickets": preview_tickets
    }'''

# Get the get_ticket_by_id route
ticket_by_id_route = '''@app.get("/tickets/{ticket_id}", response_model=TicketResponse)
def get_ticket_by_id(ticket_id: int):
    """
    Return a single ticket by ticket_id.
    Returns 404 if ticket not found.
    """
    if df_processed.empty:
        raise HTTPException(status_code=404, detail="No tickets loaded")

    ticket = df_processed[df_processed['ticket_id'] == ticket_id]

    if ticket.empty:
        raise HTTPException(
            status_code=404,
            detail=f"Ticket with id {ticket_id} not found"
        )

    return ticket.iloc[0].to_dict()'''

# Find their positions
preview_pos = content.find('@app.get("/tickets/preview")')
ticket_id_pos = content.find('@app.get("/tickets/{ticket_id}", response_model=TicketResponse)')

# Replace: first put preview, then ticket_by_id
# We need to swap the two blocks
# Remove both and reinsert in correct order
content_without_preview = content[:preview_pos] + content[preview_pos + len(preview_route):]
# Find new position of ticket_id in modified content
new_ticket_id_pos = content_without_preview.find('@app.get("/tickets/{ticket_id}", response_model=TicketResponse)')
# Insert preview before ticket_id
new_content = content_without_preview[:new_ticket_id_pos] + preview_route + "\n\n" + content_without_preview[new_ticket_id_pos:]

with open('/mnt/c/Users/Nagah/vj-ai-ticket-classifier/app/main.py', 'w') as f:
    f.write(new_content)

print("Route order fixed!")
