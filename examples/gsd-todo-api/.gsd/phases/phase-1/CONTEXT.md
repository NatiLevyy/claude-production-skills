# Phase 1 Context: Data Layer

## Decisions Made

### Database Choice
**Decision**: PostgreSQL 15 with Prisma ORM
**Rationale**:
- Strong typing with Prisma
- Easy migrations
- Good TypeScript support

### ID Strategy
**Decision**: UUID v4 for all IDs
**Rationale**:
- No sequential ID enumeration attacks
- Works well with distributed systems
- Prisma has native support

### Soft Delete
**Decision**: Nullable `deletedAt` timestamp
**Rationale**:
- Easy to recover deleted items
- Audit trail
- Simple Prisma filter: `where: { deletedAt: null }`

### Timestamps
**Decision**: `createdAt` and `updatedAt` on all models
**Rationale**:
- Standard practice
- Useful for debugging
- Prisma auto-manages `updatedAt`

## Questions Resolved
1. Q: Use integer IDs or UUIDs?
   A: UUIDs for security

2. Q: Hard delete or soft delete?
   A: Soft delete with deletedAt

3. Q: Separate auth tables?
   A: No, keep User simple for v1

## Files to Modify
- `prisma/schema.prisma`
- `prisma/seed.ts`
- `src/lib/prisma.ts`
