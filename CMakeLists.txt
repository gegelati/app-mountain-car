# Mountain car problem, as the library app_mountain_car.
add_library(app_mountain_car STATIC src/mountainCar.cpp src/mountainCar.h)
target_include_directories(app_mountain_car PUBLIC src)
target_link_libraries(app_mountain_car PUBLIC GEGELATI::GEGELATI)
