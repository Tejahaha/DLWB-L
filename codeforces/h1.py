t = int(input())
for _ in range(t):
    n, k = map(int, input().split())
    arr = list(map(int, input().split()))

    from collections import Counter

    c = Counter(arr)

    # Count missing numbers < k
    missingK = 0
    for x in range(k):
        if c[x] == 0:
            missingK += 1

    k_count = c[k]

    operations = missingK + max(0, k_count - missingK)

    print(operations)
