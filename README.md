# AI-ML_Task
AI ML System Design

## Loan Approval API

Install dependencies and start the server:

```powershell
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Open Swagger UI at `http://127.0.0.1:8000/docs`.

`POST /predict` accepts loan applicant fields and returns the predicted loan status and approved/rejected probabilities.
