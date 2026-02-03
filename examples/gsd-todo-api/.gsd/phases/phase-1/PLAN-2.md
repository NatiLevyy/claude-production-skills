# PLAN-2: Database Migration

## Task Overview
<task>
  <name>Create and Run Migration</name>
  <description>Generate and apply database migration for User and Todo tables</description>
  <type>auto</type>
</task>

## Files to Modify
<files>
  <file action="create">prisma/migrations/*/migration.sql</file>
  <file action="create">prisma/seed.ts</file>
</files>

## Implementation Steps
<action>
1. Run prisma migrate to create migration:
   `npx prisma migrate dev --name init`
2. Create seed script with:
   - Test user (for development)
   - Sample todos
3. Add seed command to package.json
4. Run seed script
</action>

## Verification
<verify>
```bash
# Check migration applied
npx prisma migrate status

# Run seed
npx prisma db seed

# Verify data
npx prisma studio
```
</verify>

## Expected Output
<expected>
- Migration file created in prisma/migrations/
- Database tables created (User, Todo)
- Seed data visible in Prisma Studio
</expected>

## Dependencies
<dependencies>
  <depends_on>PLAN-1</depends_on>
</dependencies>
