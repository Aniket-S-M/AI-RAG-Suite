FROM python:3.11

# -----------------------------
# WORK DIRECTORY
# -----------------------------

WORKDIR /app

# -----------------------------
# COPY FILES
# -----------------------------

COPY . .

# -----------------------------
# INSTALL DEPENDENCIES
# -----------------------------

RUN pip install --no-cache-dir -r requirements.txt

# -----------------------------
# EXPOSE PORT
# -----------------------------

EXPOSE 8000

# -----------------------------
# START FASTAPI
# -----------------------------

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]