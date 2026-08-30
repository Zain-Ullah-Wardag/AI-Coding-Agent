"""
Employee CRUD API routes.
"""

from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session
from sqlalchemy import func, desc

from app.database import get_db
from app.models import Employee
from app.schemas import (
    EmployeeCreate,
    EmployeeUpdate,
    EmployeeResponse,
    EmployeeListResponse,
    DepartmentStats,
    APIResponse,
)

router = APIRouter()


@router.get("/", response_model=EmployeeListResponse)
async def list_employees(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(10, ge=1, le=100, description="Items per page"),
    department: Optional[str] = Query(None, description="Filter by department"),
    is_active: Optional[bool] = Query(None, description="Filter by active status"),
    search: Optional[str] = Query(None, description="Search by name or email"),
    db: Session = Depends(get_db),
):
    """
    List all employees with pagination and filtering.
    """
    # Base query
    query = db.query(Employee)
    
    # Apply filters
    if department:
        query = query.filter(Employee.department == department)
    
    if is_active is not None:
        query = query.filter(Employee.is_active == is_active)
    
    if search:
        search_term = f"%{search}%"
        query = query.filter(
            (Employee.first_name.ilike(search_term)) |
            (Employee.last_name.ilike(search_term)) |
            (Employee.email.ilike(search_term)) |
            (Employee.employee_id.ilike(search_term))
        )
    
    # Get total count
    total = query.count()
    
    # Apply pagination
    offset = (page - 1) * page_size
    employees = query.order_by(desc(Employee.created_at)).offset(offset).limit(page_size).all()
    
    return EmployeeListResponse(
        total=total,
        page=page,
        page_size=page_size,
        employees=[EmployeeResponse.model_validate(emp) for emp in employees],
    )


@router.get("/departments/stats", response_model=List[DepartmentStats])
async def get_department_stats(db: Session = Depends(get_db)):
    """
    Get statistics for each department.
    """
    results = (
        db.query(
            Employee.department,
            func.count(Employee.id).label("employee_count"),
            func.avg(Employee.salary).label("average_salary"),
            func.sum(Employee.salary).label("total_salary"),
        )
        .filter(Employee.is_active == True)
        .group_by(Employee.department)
        .order_by(desc("employee_count"))
        .all()
    )
    
    return [
        DepartmentStats(
            department=r.department,
            employee_count=r.employee_count,
            average_salary=round(r.average_salary, 2),
            total_salary=round(r.total_salary, 2),
        )
        for r in results
    ]


@router.get("/{employee_id}", response_model=EmployeeResponse)
async def get_employee(employee_id: str, db: Session = Depends(get_db)):
    """
    Get a specific employee by their employee ID.
    """
    employee = db.query(Employee).filter(Employee.employee_id == employee_id).first()
    
    if not employee:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Employee with ID '{employee_id}' not found",
        )
    
    return EmployeeResponse.model_validate(employee)


@router.post("/", response_model=EmployeeResponse, status_code=status.HTTP_201_CREATED)
async def create_employee(employee: EmployeeCreate, db: Session = Depends(get_db)):
    """
    Create a new employee.
    """
    # Check if employee_id already exists
    existing = db.query(Employee).filter(Employee.employee_id == employee.employee_id).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Employee with ID '{employee.employee_id}' already exists",
        )
    
    # Check if email already exists
    existing_email = db.query(Employee).filter(Employee.email == employee.email).first()
    if existing_email:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Employee with email '{employee.email}' already exists",
        )
    
    # Create employee
    db_employee = Employee(**employee.model_dump())
    db.add(db_employee)
    db.commit()
    db.refresh(db_employee)
    
    return EmployeeResponse.model_validate(db_employee)


@router.put("/{employee_id}", response_model=EmployeeResponse)
async def update_employee(
    employee_id: str,
    employee_update: EmployeeUpdate,
    db: Session = Depends(get_db),
):
    """
    Update an existing employee.
    """
    db_employee = db.query(Employee).filter(Employee.employee_id == employee_id).first()
    
    if not db_employee:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Employee with ID '{employee_id}' not found",
        )
    
    # Check email uniqueness if being updated
    if employee_update.email and employee_update.email != db_employee.email:
        existing_email = db.query(Employee).filter(
            Employee.email == employee_update.email,
            Employee.id != db_employee.id,
        ).first()
        if existing_email:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Employee with email '{employee_update.email}' already exists",
            )
    
    # Update fields
    update_data = employee_update.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(db_employee, field, value)
    
    db.commit()
    db.refresh(db_employee)
    
    return EmployeeResponse.model_validate(db_employee)


@router.delete("/{employee_id}", response_model=APIResponse)
async def delete_employee(employee_id: str, db: Session = Depends(get_db)):
    """
    Delete an employee (hard delete).
    """
    db_employee = db.query(Employee).filter(Employee.employee_id == employee_id).first()
    
    if not db_employee:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Employee with ID '{employee_id}' not found",
        )
    
    db.delete(db_employee)
    db.commit()
    
    return APIResponse(
        success=True,
        message=f"Employee '{employee_id}' deleted successfully",
    )


@router.patch("/{employee_id}/deactivate", response_model=EmployeeResponse)
async def deactivate_employee(employee_id: str, db: Session = Depends(get_db)):
    """
    Deactivate an employee (soft delete).
    """
    db_employee = db.query(Employee).filter(Employee.employee_id == employee_id).first()
    
    if not db_employee:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Employee with ID '{employee_id}' not found",
        )
    
    db_employee.is_active = False
    db.commit()
    db.refresh(db_employee)
    
    return EmployeeResponse.model_validate(db_employee)


@router.patch("/{employee_id}/activate", response_model=EmployeeResponse)
async def activate_employee(employee_id: str, db: Session = Depends(get_db)):
    """
    Reactivate an employee.
    """
    db_employee = db.query(Employee).filter(Employee.employee_id == employee_id).first()
    
    if not db_employee:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Employee with ID '{employee_id}' not found",
        )
    
    db_employee.is_active = True
    db.commit()
    db.refresh(db_employee)
    
    return EmployeeResponse.model_validate(db_employee)
