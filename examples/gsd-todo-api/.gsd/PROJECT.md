# Todo API Project

## Vision
A simple, production-ready REST API for managing todo items with user authentication.

## Problem
Users need a reliable backend for their todo applications with proper authentication and data persistence.

## Target User
- Frontend developers building todo apps
- Teams needing a shared task management backend

## Tech Stack
- **Runtime**: Node.js 20 LTS
- **Framework**: Express.js
- **Database**: PostgreSQL 15
- **ORM**: Prisma
- **Authentication**: JWT
- **Validation**: Zod
- **Testing**: Jest + Supertest

## Success Criteria
1. CRUD operations for todos (create, read, update, delete)
2. User authentication (register, login, logout)
3. Todo ownership (users can only access their own todos)
4. Soft delete for todos
5. Pagination for list endpoints
6. 80%+ test coverage

## Non-Goals (v1)
- Real-time updates (WebSocket)
- Team sharing
- File attachments
- Due date reminders

## Architecture Decisions
- RESTful API design
- Stateless JWT authentication
- Database-level soft delete
- UUID for all IDs (not sequential)
