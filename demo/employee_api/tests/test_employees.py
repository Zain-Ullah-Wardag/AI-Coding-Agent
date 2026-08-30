"""
Tests for the Employee Management API.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.database import Base, get_db
from app.models import Employee


# Test database setup
SQLALCHEMY_DATABASE_URL = "sqlite:///:memory:"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def override_get_db():
    """Override database dependency for testing."""
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


# Override the dependency
app.dependency_overrides[get_db] = override_get_db


@pytest.fixture(autouse=True)
def setup_database():
    """Create tables before each test and drop after."""
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


@pytest.fixture
def sample_employee_data():
    """Sample employee data for testing."""
    return {
        "employee_id": "EMP001",
        "first_name": "John",
        "last_name": "Doe",
        "email": "john.doe@example.com",
        "phone": "555-1234",
        "department": "Engineering",
        "position": "Software Engineer",
        "salary": 75000.00,
    }


@pytest.fixture
def created_employee(client, sample_employee_data):
    """Create and return an employee for testing."""
    response = client.post("/api/v1/employees/", json=sample_employee_data)
    return response.json()


class TestHealthEndpoints:
    """Test health check endpoints."""
    
    def test_root_endpoint(self, client):
        """Test root endpoint returns API info."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Employee Management API"
        assert "version" in data
    
    def test_health_check(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"


class TestEmployeeCreation:
    """Test employee creation endpoints."""
    
    def test_create_employee_success(self, client, sample_employee_data):
        """Test successful employee creation."""
        response = client.post("/api/v1/employees/", json=sample_employee_data)
        assert response.status_code == 201
        data = response.json()
        
        assert data["employee_id"] == sample_employee_data["employee_id"]
        assert data["first_name"] == sample_employee_data["first_name"]
        assert data["last_name"] == sample_employee_data["last_name"]
        assert data["email"] == sample_employee_data["email"]
        assert data["department"] == sample_employee_data["department"]
        assert data["position"] == sample_employee_data["position"]
        assert data["salary"] == sample_employee_data["salary"]
        assert data["is_active"] is True
    
    def test_create_employee_duplicate_id(self, client, sample_employee_data):
        """Test creating employee with duplicate ID fails."""
        # Create first employee
        client.post("/api/v1/employees/", json=sample_employee_data)
        
        # Try to create duplicate
        response = client.post("/api/v1/employees/", json=sample_employee_data)
        assert response.status_code == 400
        assert "already exists" in response.json()["detail"]
    
    def test_create_employee_duplicate_email(self, client, sample_employee_data):
        """Test creating employee with duplicate email fails."""
        # Create first employee
        client.post("/api/v1/employees/", json=sample_employee_data)
        
        # Modify employee_id but keep same email
        sample_employee_data["employee_id"] = "EMP002"
        response = client.post("/api/v1/employees/", json=sample_employee_data)
        assert response.status_code == 400
        assert "email" in response.json()["detail"].lower()
    
    def test_create_employee_invalid_email(self, client, sample_employee_data):
        """Test creating employee with invalid email fails."""
        sample_employee_data["email"] = "not-an-email"
        response = client.post("/api/v1/employees/", json=sample_employee_data)
        assert response.status_code == 422  # Validation error
    
    def test_create_employee_negative_salary(self, client, sample_employee_data):
        """Test creating employee with negative salary fails."""
        sample_employee_data["salary"] = -1000
        response = client.post("/api/v1/employees/", json=sample_employee_data)
        assert response.status_code == 422


class TestEmployeeRetrieval:
    """Test employee retrieval endpoints."""
    
    def test_get_employee_success(self, client, created_employee):
        """Test getting a specific employee."""
        employee_id = created_employee["employee_id"]
        response = client.get(f"/api/v1/employees/{employee_id}")
        
        assert response.status_code == 200
        assert response.json()["employee_id"] == employee_id
    
    def test_get_employee_not_found(self, client):
        """Test getting non-existent employee."""
        response = client.get("/api/v1/employees/NONEXISTENT")
        assert response.status_code == 404
    
    def test_list_employees_empty(self, client):
        """Test listing employees when none exist."""
        response = client.get("/api/v1/employees/")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 0
        assert data["employees"] == []
    
    def test_list_employees_with_data(self, client, created_employee):
        """Test listing employees."""
        response = client.get("/api/v1/employees/")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert len(data["employees"]) == 1
    
    def test_list_employees_pagination(self, client):
        """Test employee list pagination."""
        # Create multiple employees
        for i in range(15):
            emp_data = {
                "employee_id": f"EMP{i:03d}",
                "first_name": f"First{i}",
                "last_name": f"Last{i}",
                "email": f"test{i}@example.com",
                "department": "Engineering",
                "position": "Developer",
                "salary": 50000,
            }
            client.post("/api/v1/employees/", json=emp_data)
        
        # Test pagination
        response = client.get("/api/v1/employees/?page=1&page_size=5")
        data = response.json()
        assert data["total"] == 15
        assert data["page"] == 1
        assert data["page_size"] == 5
        assert len(data["employees"]) == 5
        
        # Second page
        response = client.get("/api/v1/employees/?page=2&page_size=5")
        data = response.json()
        assert data["page"] == 2
        assert len(data["employees"]) == 5
    
    def test_list_employees_filter_by_department(self, client):
        """Test filtering employees by department."""
        # Create employees in different departments
        for dept, count in [("Engineering", 3), ("Sales", 2)]:
            for i in range(count):
                emp_data = {
                    "employee_id": f"EMP_{dept[:3]}{i}",
                    "first_name": f"First{i}",
                    "last_name": f"Last{i}",
                    "email": f"test_{dept[:3]}{i}@example.com",
                    "department": dept,
                    "position": "Developer",
                    "salary": 50000,
                }
                client.post("/api/v1/employees/", json=emp_data)
        
        # Filter by Engineering
        response = client.get("/api/v1/employees/?department=Engineering")
        data = response.json()
        assert data["total"] == 3


class TestEmployeeUpdate:
    """Test employee update endpoints."""
    
    def test_update_employee_success(self, client, created_employee):
        """Test updating an employee."""
        employee_id = created_employee["employee_id"]
        update_data = {"first_name": "Jane", "salary": 80000}
        
        response = client.put(f"/api/v1/employees/{employee_id}", json=update_data)
        
        assert response.status_code == 200
        data = response.json()
        assert data["first_name"] == "Jane"
        assert data["salary"] == 80000
        # Other fields unchanged
        assert data["last_name"] == created_employee["last_name"]
    
    def test_update_employee_not_found(self, client):
        """Test updating non-existent employee."""
        response = client.put("/api/v1/employees/NONEXISTENT", json={"first_name": "Test"})
        assert response.status_code == 404
    
    def test_update_employee_invalid_salary(self, client, created_employee):
        """Test updating employee with invalid salary."""
        employee_id = created_employee["employee_id"]
        response = client.put(
            f"/api/v1/employees/{employee_id}",
            json={"salary": -1000}
        )
        assert response.status_code == 422


class TestEmployeeDeletion:
    """Test employee deletion endpoints."""
    
    def test_delete_employee_success(self, client, created_employee):
        """Test deleting an employee."""
        employee_id = created_employee["employee_id"]
        response = client.delete(f"/api/v1/employees/{employee_id}")
        
        assert response.status_code == 200
        assert response.json()["success"] is True
        
        # Verify deletion
        response = client.get(f"/api/v1/employees/{employee_id}")
        assert response.status_code == 404
    
    def test_delete_employee_not_found(self, client):
        """Test deleting non-existent employee."""
        response = client.delete("/api/v1/employees/NONEXISTENT")
        assert response.status_code == 404


class TestEmployeeActivation:
    """Test employee activation/deactivation endpoints."""
    
    def test_deactivate_employee(self, client, created_employee):
        """Test deactivating an employee."""
        employee_id = created_employee["employee_id"]
        response = client.patch(f"/api/v1/employees/{employee_id}/deactivate")
        
        assert response.status_code == 200
        assert response.json()["is_active"] is False
    
    def test_activate_employee(self, client, created_employee):
        """Test activating an employee."""
        employee_id = created_employee["employee_id"]
        
        # First deactivate
        client.patch(f"/api/v1/employees/{employee_id}/deactivate")
        
        # Then activate
        response = client.patch(f"/api/v1/employees/{employee_id}/activate")
        assert response.status_code == 200
        assert response.json()["is_active"] is True


class TestDepartmentStats:
    """Test department statistics endpoint."""
    
    def test_department_stats(self, client):
        """Test getting department statistics."""
        # Create employees in different departments
        departments = [
            ("Engineering", [70000, 80000, 90000]),
            ("Sales", [50000, 60000]),
        ]
        
        for dept, salaries in departments:
            for i, salary in enumerate(salaries):
                emp_data = {
                    "employee_id": f"EMP_{dept[:3]}{i}",
                    "first_name": f"First{i}",
                    "last_name": f"Last{i}",
                    "email": f"test_{dept[:3]}{i}@example.com",
                    "department": dept,
                    "position": "Developer",
                    "salary": salary,
                }
                client.post("/api/v1/employees/", json=emp_data)
        
        response = client.get("/api/v1/employees/departments/stats")
        assert response.status_code == 200
        
        data = response.json()
        assert len(data) == 2
        
        # Check Engineering stats
        eng_stats = next(s for s in data if s["department"] == "Engineering")
        assert eng_stats["employee_count"] == 3
        assert eng_stats["average_salary"] == 80000.0
        assert eng_stats["total_salary"] == 240000.0
