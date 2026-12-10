FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python scripts/prepare_imdb.py && python main.py train --data data/imdb_reviews.csv
ENV HOST=0.0.0.0
ENV PORT=8000
EXPOSE 8000
CMD ["python", "app.py"]
