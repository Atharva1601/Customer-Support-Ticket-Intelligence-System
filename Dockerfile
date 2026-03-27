FROM continuumio/miniconda3

WORKDIR /app

COPY environment.yml .

# Create env
RUN conda env create -f environment.yml

# Activate env properly for ALL future commands
ENV PATH /opt/conda/envs/nlp-tis/bin:$PATH

# Verify correct python (debug safety)
RUN python -c "import sys; print(sys.executable)"

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]