# Employee Management API

A FastAPI-based REST API for managing employee records with SQLite database.

## Features

- **CRUD Operations**: Create, Read, Update, and Delete employees
- **Pagination**: Paginated employee listing
- **Filtering**: Filter by department, active status
- **Search**: Search by name, email, or employee ID
- **Validation**: Comprehensive input validation
- **Department Statistics**: Aggregate statistics per department
- **Soft Delete**: Deactivate employees without deletion

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Run the Server

```bash
# Using uvicorn directly
uvicorn app.main:app --reload

# Or using Python
python -m app.main
```

The API will be available at:
- API Root: http://localhost:8000
- Documentation: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### Run Tests

```bash
pytest tests/ -v
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/v1/employees/` | List all employees (paginated) |
| GET | `/api/v1/employees/{id}` | Get employee by ID |
| POST | `/api/v1/employees/` | Create new employee |
| PUT | `/api/v1/employees/{id}` | Update employee |
| DELETE | `/api/v1/employees/{id}` | Delete employee |
| PATCH | `/api/v1/employees/{id}/deactivate` | Deactivate employee |
| PATCH | `/api/v1/employees/{id}/activate` | Activate employee |
| GET | `/api/v1/employees/departments/stats` | Get department statistics |

### Query Parameters for List Endpoint

- `page`: Page number (default: 1)
- `page_size`: Items per page (default: 10, max: 100)
- `department`: Filter by department
- `is_active`: Filter by active status
- `search`: Search by name, email, or employee ID

## Example Usage

### Create Employee

```bash
curl -X POST "http://localhost:8000/api/v1/employees/" \
  -H "Content-Type: application/json" \
  -d '{
    "employee_id": "EMP001",
    "first_name": "John",
    "last_name": "Doe",
    "email": "john.doe@example.com",
    "phone": "555-1234",
    "department": "Engineering",
    "position": "Software Engineer",
    "salary": 75000.00
  }'
```

### List Employees

```bash
curl "http://localhost:8000/api/v1/employees/?page=1&page_size=10"
```

### Update Employee

```bash
curl -X PUT "http://localhost:8000/api/v1/employees/EMP001" \
  -H "Content-Type: application/json" \
  -d '{
    "salary": 80000.00,
    "position": "Senior Software Engineer"
  }'
```

## Project Structure

```
employee_api/
├── app/
│   ├── __init__.py
│   ├── main.py           # FastAPI application
│   ├── models.py         # SQLAlchemy models
│   ├── schemas.py        # Pydantic schemas
│   ├── database.py       # Database configuration
│   └── routes/
│       ├── __init__.py
│       └── employees.py  # Employee CRUD routes
├── tests/
│   ├── __init__.py
│   └── test_employees.py # Test suite
├── requirements.txt
└── README.md
```

## Configuration

Environment variables:

- `DATABASE_URL`: Database connection string (default: `sqlite:///./employee_api.db`)

## License

MIT
