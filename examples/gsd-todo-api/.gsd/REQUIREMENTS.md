# Requirements

## V1 Requirements (Current)

### Authentication
- [ ] POST /auth/register - Create new user
- [ ] POST /auth/login - Get JWT token
- [ ] POST /auth/logout - Invalidate token
- [ ] GET /auth/me - Get current user

### Todos
- [ ] GET /todos - List user's todos (paginated)
- [ ] POST /todos - Create new todo
- [ ] GET /todos/:id - Get single todo
- [ ] PUT /todos/:id - Update todo
- [ ] DELETE /todos/:id - Soft delete todo

### Data Model
```prisma
model User {
  id        String   @id @default(uuid())
  email     String   @unique
  password  String   // hashed
  todos     Todo[]
  createdAt DateTime @default(now())
  updatedAt DateTime @updatedAt
}

model Todo {
  id          String    @id @default(uuid())
  title       String
  description String?
  completed   Boolean   @default(false)
  userId      String
  user        User      @relation(fields: [userId], references: [id])
  deletedAt   DateTime? // soft delete
  createdAt   DateTime  @default(now())
  updatedAt   DateTime  @updatedAt
}
```

### Validation
- Email format validation
- Password minimum 8 characters
- Title required, max 200 chars
- Description optional, max 2000 chars

### Error Handling
- Consistent error response format
- Proper HTTP status codes
- Validation error details

## V2 Requirements (Future)
- Team workspaces
- Todo categories/tags
- Due dates with reminders
- File attachments
