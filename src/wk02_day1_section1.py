"""Week 2 Day 1 - Section 1: A basic Pydantic model."""

from typing import Optional
from pydantic import BaseModel


# Define the structure of a User.
class User(BaseModel):
    name: str
    age: int
    email: Optional[str] = None


# Create the first User object.
u = User(name="Asha", age=29)

print("u              :", u)
print("u.model_dump() :", u.model_dump())


# Create another User object.
# Pydantic converts the string "30" into integer 30.
u2 = User(name="Bo", age="30")

print("age='30'       :", u2.age, type(u2.age).__name__)