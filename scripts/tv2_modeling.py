"""Giữ lệnh chạy cũ cho các thành viên đã sử dụng scripts/tv2_modeling.py."""

if __package__:
    from .train import main
else:
    from train import main

if __name__ == "__main__":
    main()
