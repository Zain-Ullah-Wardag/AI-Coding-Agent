"""
Pydantic schemas for request/response validation.
"""

from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, EmailStr, Field, validator


class EmployeeBase(BaseModel):
    """Base employee schema with common fields."""
    
    first_name: str = Field(..., min_length=1, max_length=100, description="Employee's first name")
    last_name: str = Field(..., min_length=1, max_length=100, description="Employee's last name")
    email: EmailStr = Field(..., description="Employee's email address")
    phone: Optional[str] = Field(None, max_length=20, description="Employee's phone number")
    department: str = Field(..., min_length=1, max_length=100, description="Department name")
    position: str = Field(..., min_length=1, max_length=100, description="Job position")
    salary: float = Field(..., gt=0, description="Annual salary")
    
    @validator("salary")
    def validate_salary(cls, v):
        """Validate salary is positive."""
        if v <= 0:
            raise ValueError("Salary must be positive")
        return round(v, 2)
    
    @validator("first_name", "last_name")
    def validate_names(cls, v):
        """Validate names are not empty strings."""
        if not v or not v.strip():
            raise ValueError("Name cannot be empty")
        return v.strip().title()


class EmployeeCreate(EmployeeBase):
    """Schema for creating a new employee."""
    
    employee_id: str = Field(..., min_length=1, max_length=50, description="Unique employee ID")
    
    @validator("employee_id")
    def validate_employee_id(cls, v):
        """Validate employee ID format."""
        if not v or not v.strip():
            raise ValueError("Employee ID cannot be empty")
        return v.strip().upper()


class EmployeeUpdate(BaseModel):
    """Schema for updating an employee (all fields optional)."""
    
    first_name: Optional[str] = Field(None, min_length=1, max_length=100)
    last_name: Optional[str] = Field(None, min_length=1, max_length=100)
    email: Optional[EmailStr] = None
    phone: Optional[str] = Field(None, max_length=20)
    department: Optional[str] = Field(None, min_length=1, max_length=100)
    position: Optional[str] = Field(None, min_length=1, max_length=100)
    salary: Optional[float] = Field(None, gt=0)
    is_active: Optional[bool] = None
    
    @validator("salary")
    def validate_salary(cls, v):
        """Validate salary is positive if provided."""
        if v is not None and v <= 0:
            raise ValueError("Salary must be positive")
        return round(v, 2) if v else v


class EmployeeResponse(EmployeeBase):
    """Schema for employee response."""
    
    id: int
    employee_id: str
    full_name: str
    hire_date: Optional[datetime]
    is_active: bool
    created_at: Optional[datetime]
    updated_at: Optional[datetime]
    
    class Config:
        from_attributes = True


class EmployeeListResponse(BaseModel):
    """Schema for paginated employee list."""
    
    total: int = Field(..., description="Total number of employees")
    page: int = Field(..., description="Current page number")
    page_size: int = Field(..., description="Number of items per page")
    employees: List[EmployeeResponse] = Field(..., description="List of employees")


class DepartmentStats(BaseModel):
    """Schema for department statistics."""
    
    department: str
    employee_count: int
    average_salary: float
    total_salary: float


class APIResponse(BaseModel):
    """Generic API response schema."""
    
    success: bool
    message: str
    data: Optional[dict] = None
