# PLAN-1: Prisma Schema Setup

## Task Overview
<task>
  <name>Setup Prisma Schema</name>
  <description>Create the database schema with User and Todo models</description>
  <type>auto</type>
</task>

## Files to Modify
<files>
  <file action="create">prisma/schema.prisma</file>
  <file action="create">src/lib/prisma.ts</file>
</files>

## Implementation Steps
<action>
1. Initialize Prisma with PostgreSQL provider
2. Define User model with:
   - id (UUID)
   - email (unique)
   - password (hashed string)
   - todos relation
   - timestamps
3. Define Todo model with:
   - id (UUID)
   - title
   - description (optional)
   - completed (boolean)
   - userId (foreign key)
   - deletedAt (nullable for soft delete)
   - timestamps
4. Create Prisma client singleton
</action>

## Verification
<verify>
```bash
npx prisma validate
npx prisma generate
```
</verify>

## Expected Output
<expected>
- Prisma schema validates without errors
- Prisma client generates successfully
- TypeScript types available for User and Todo
</expected>

## Dependencies
<dependencies>
  <depends_on>none</depends_on>
</dependencies>
