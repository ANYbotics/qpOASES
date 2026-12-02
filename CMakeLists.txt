##
##     This file is part of qpOASES.
##
##     qpOASES -- An Implementation of the Online Active Set Strategy.
##     Copyright (C) 2007-2017 by Hans Joachim Ferreau, Andreas Potschka,
##     Christian Kirches et al. All rights reserved.
##
##     qpOASES is free software; you can redistribute it and/or
##     modify it under the terms of the GNU Lesser General Public
##     License as published by the Free Software Foundation; either
##     version 2.1 of the License, or (at your option) any later version.
##
##     qpOASES is distributed in the hope that it will be useful,
##     but WITHOUT ANY WARRANTY; without even the implied warranty of
##     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
##     See the GNU Lesser General Public License for more details.
##
##     You should have received a copy of the GNU Lesser General Public
##     License along with qpOASES; if not, write to the Free Software
##     Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA
##

##
##     Filename:  CMakeLists.txt
##     Author:    Hans Joachim Ferreau (thanks to Milan Vukov), Aravind Vijayan (ANYbotics)
##     Version:   3.2.1
##

# Builds the library as the plain CMake package qp_oases, which exports the target qp_oases::qp_oases and installs the
# headers as <qp_oases/...>.

cmake_minimum_required(VERSION 3.28)
project(qp_oases VERSION 3.2.1 LANGUAGES CXX)

option(BUILD_TESTING "Build the examples and the tests" OFF)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(CMAKE_CXX_STANDARD 17)
# Vendored upstream qpOASES: its warnings are not ours to fix.
set(CMAKE_COMPILE_WARNING_AS_ERROR OFF)

add_compile_options(-Wall -pedantic -Wfloat-equal -Wshadow -DLINUX -finline-functions -D__NO_COPYRIGHT__ -D__SUPPRESSANYOUTPUT__ -D__AVOID_LA_NAMING_CONFLICTS__)
add_compile_options(-Wno-overloaded-virtual)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_library(${PROJECT_NAME} SHARED
  src/BLASReplacement.cpp
  src/Bounds.cpp
  src/Constraints.cpp
  src/Flipper.cpp
  src/Indexlist.cpp
  src/LAPACKReplacement.cpp
  src/Matrices.cpp
  src/MessageHandling.cpp
  src/Options.cpp
  src/OQPinterface.cpp
  src/QProblem.cpp
  src/QProblemB.cpp
  src/SolutionAnalysis.cpp
  src/SparseSolver.cpp
  src/SQProblem.cpp
  src/SQProblemSchur.cpp
  src/SubjectTo.cpp
  src/Utils.cpp
  )
add_library(${PROJECT_NAME}::${PROJECT_NAME} ALIAS ${PROJECT_NAME})

# The SONAME of upstream qpOASES 3.2.
set_target_properties(${PROJECT_NAME} PROPERTIES
  VERSION ${PROJECT_VERSION}
  SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}
  )

target_include_directories(${PROJECT_NAME}
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  )

install(DIRECTORY include/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  )

install(TARGETS ${PROJECT_NAME}
  EXPORT ${PROJECT_NAME}Targets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  )

set(CONFIG_INSTALL_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME})
install(EXPORT ${PROJECT_NAME}Targets
  NAMESPACE ${PROJECT_NAME}::
  DESTINATION ${CONFIG_INSTALL_DIR}
  )
configure_package_config_file(cmake/${PROJECT_NAME}Config.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
  INSTALL_DESTINATION ${CONFIG_INSTALL_DIR}
  )
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake
  COMPATIBILITY SameMinorVersion
  )
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake
  DESTINATION ${CONFIG_INSTALL_DIR}
  )

##########
## Test ##
##########

if(BUILD_TESTING)
  enable_testing()

  set(EXAMPLE_NAMES
    example1
    example1a
    example1b
    example2
    example3
    example3b
    example4
    example5
    exampleLP
    qrecipe
    qrecipeSchur
    )

  foreach(ELEMENT ${EXAMPLE_NAMES})
    add_executable(${PROJECT_NAME}_${ELEMENT}
      examples/${ELEMENT}.cpp
      )
    target_link_libraries(${PROJECT_NAME}_${ELEMENT}
      ${PROJECT_NAME}
      )
  endforeach()

  find_package(GTest REQUIRED)
  include(GoogleTest)

  add_executable(test_${PROJECT_NAME}
    test/TestExample1.cpp
    test/TestExample1a.cpp
    test/TestExample1b.cpp
    test/TestExample2.cpp
    test/TestExample4.cpp
    test/TestExample5.cpp
    test/TestExample6.cpp
    test/TestExample7.cpp
    test/TestExampleLP.cpp
    test/TestExternalCholesky1.cpp
    test/TestGradientShift.cpp
    test/TestGuessedWS1.cpp
    test/TestIdentitySQProblem.cpp
    test/TestIndexList.cpp
    test/TestInfeasible1.cpp
    test/TestInitShortcuts.cpp
    test/TestJanick1.cpp
    test/TestJanick2.cpp
    test/TestMatrices.cpp
    test/TestReleaseBug.cpp
    test/TestSmallSchur.cpp
    test/TestVanBareIsUnboundedQP.cpp
    )
  target_link_libraries(test_${PROJECT_NAME} ${PROJECT_NAME} GTest::gtest_main)
  add_test(NAME test_${PROJECT_NAME} COMMAND test_${PROJECT_NAME})
endif()
